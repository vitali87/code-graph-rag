from __future__ import annotations

import builtins
import functools
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from collections.abc import Callable, Generator, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, Self
from unittest.mock import MagicMock, call

import pytest
from loguru import logger

from codebase_rag import config as cgr_config
from codebase_rag import constants as rag_cs
from codebase_rag import engine_frame, graph_audit
from codebase_rag.capture import CaptureSelection
from codebase_rag.checkout_state import state_file
from codebase_rag.config import ModelConfig, settings
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.language_spec import LANGUAGE_SPECS, get_language_for_extension
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers import native_trees
from codebase_rag.parsers.py.ast_analyzer import clear_scope_facts
from codebase_rag.tests.engine_modes import (
    PASS_FAILURE_LEVEL,
    PASS_FAILURE_PREFIXES,
    SCRATCH_RUN_KEY,
)
from codebase_rag.types_defs import GraphNodeRecord, GraphRelRecord

if TYPE_CHECKING:
    pass  # ty: ignore[unresolved-import]

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

# pytester drives the cgr-trace pytest plugin end-to-end in its own sessions;
# check_isolation_helpers holds the `indexed` fixture the `cgr check --isolated`
# test modules share (a module's own `indexed` fixture still takes precedence).
pytest_plugins = ["pytester", "check_isolation_helpers", "fake_go_toolchain"]

# The milvus-lite tests start gRPC in the worker. Where a child is a real fork
# (macOS), gRPC's fork handlers then log "FD from fork parent still in poll
# list" at INFO into every later child's stderr, which the tests that read a
# child's exact output catch. Set before any test imports gRPC.
os.environ.setdefault("GRPC_VERBOSITY", "ERROR")
# Quieting those handlers did not stop them running in every macOS child
# between fork and exec, and children there have died without a word: a
# build-lock holder that never printed, a toolchain probe that exited
# non-zero, a benchmark child killed by SIGTRAP. Every child the suite spawns
# execs at once, the case gRPC's fork-support doc says to turn the handlers
# off for; set to false, gRPC registers none.
os.environ["GRPC_ENABLE_FORK_SUPPORT"] = "false"


class NodeProtocol(Protocol):
    @property
    def type(self) -> str: ...
    @property
    def children(self) -> list[Self]: ...
    @property
    def named_children(self) -> list[Self]: ...
    @property
    def named_child_count(self) -> int: ...
    @property
    def parent(self) -> Self | None: ...
    @property
    def text(self) -> bytes: ...
    def child_by_field_name(self, name: str) -> Self | None: ...


@dataclass
class MockNode:
    node_type: str
    node_children: list[MockNode] = field(default_factory=list)
    node_parent: MockNode | None = None
    node_fields: dict[str, MockNode | None] = field(default_factory=dict)
    node_text: bytes = b""

    @property
    def type(self) -> str:
        return self.node_type

    @property
    def id(self) -> int:
        # Real tree-sitter nodes expose a per-parse identity; object identity
        # is the mock's equivalent.
        return builtins.id(self)

    @property
    def children(self) -> list[MockNode]:
        return self.node_children

    @property
    def named_children(self) -> list[MockNode]:
        return self.node_children

    @property
    def named_child_count(self) -> int:
        return len(self.node_children)

    @property
    def parent(self) -> MockNode | None:
        return self.node_parent

    @parent.setter
    def parent(self, value: MockNode | None) -> None:
        self.node_parent = value

    @property
    def text(self) -> bytes:
        return self.node_text

    def child_by_field_name(self, name: str) -> MockNode | None:
        return self.node_fields.get(name)


def patch_active_model(
    monkeypatch: pytest.MonkeyPatch, name: str, config: ModelConfig | None
) -> None:
    # pydantic keeps private attributes out of the instance __dict__, and
    # pytest 9.2's monkeypatch.setattr restores from that __dict__, so its undo
    # deletes the attribute and every later test reading it fails. Patching
    # the dict pydantic keeps them in restores the value it found.
    private = settings.__pydantic_private__
    assert private is not None
    monkeypatch.setitem(private, name, config)


def create_mock_node(
    node_type: str,
    text: str = "",
    fields: dict[str, MockNode | None] | None = None,
    children: list[MockNode] | None = None,
    parent: MockNode | None = None,
) -> MockNode:
    node = MockNode(
        node_type=node_type,
        node_children=children or [],
        node_parent=parent,
        node_fields=fields or {},
        node_text=text.encode(),
    )
    for child in node.node_children:
        child.node_parent = node
    return node


logger.remove()


@pytest.fixture(autouse=True)
def _fail_on_swallowed_pass_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[list[str], None, None]:
    """Fail any test whose indexing run swallowed a pass failure (issue #1070).

    Armed around `GraphUpdater.run` rather than around the whole test, and
    autouse rather than folded into the updater helpers. Most test files build
    an updater and call `run()` themselves, so a gate the next test bypasses by
    not calling a helper is no gate; and scoping it to the run keeps it off the
    unit tests that call a parser directly to exercise its own error path.

    A test that means to index a broken file requests this fixture, asserts on
    the list and clears it. The `both` engine mode's scratch runs happen inside
    the test's `run` and report their own failures with the comparison, so
    what they log is left out (`engine_modes.swallowed_failures`).
    """
    failures: list[str] = []
    original_run = GraphUpdater.run

    def run_watching_for_pass_failures(self: GraphUpdater, force: bool = False) -> None:
        sink_id = logger.add(
            lambda message: failures.append(message.record["message"]),
            level=PASS_FAILURE_LEVEL,
            filter=lambda record: (
                record["message"].startswith(PASS_FAILURE_PREFIXES)
                and SCRATCH_RUN_KEY not in record["extra"]
            ),
        )
        try:
            original_run(self, force)
        finally:
            logger.remove(sink_id)

    monkeypatch.setattr(GraphUpdater, "run", run_watching_for_pass_failures)
    yield failures
    assert_no_pass_failures(failures)


def assert_no_pass_failures(failures: list[str]) -> None:
    assert not failures, "a per-file pass failed:\n" + "\n".join(failures)


def module_delete_paths(write_calls: Iterable[Any]) -> list[str]:
    """The paths whose module subtrees the recorded `execute_write` calls
    delete, once for each delete that names the path: CYPHER_DELETE_MODULE
    names one, and CYPHER_DELETE_MODULES, the re-parse's, a batch."""
    paths: list[str] = []
    for write in write_calls:
        if not write.args:
            continue
        query, params = write.args[0], write.args[1] if len(write.args) > 1 else {}
        if query == rag_cs.CYPHER_DELETE_MODULE:
            paths.append(params[rag_cs.KEY_PATH])
        elif query == rag_cs.CYPHER_DELETE_MODULES:
            paths.extend(params[rag_cs.CYPHER_PARAM_PATHS])
    return paths


def is_module_delete(query: str) -> bool:
    """Whether `query` deletes module subtrees, one or a batch."""
    return query in (rag_cs.CYPHER_DELETE_MODULE, rag_cs.CYPHER_DELETE_MODULES)


def _toggle_native_walk(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    bridge: Callable[[], object],
    missing_reason: str,
) -> Generator[None, None, None]:
    if request.param and bridge() is None:
        pytest.skip(missing_reason)
    monkeypatch.setattr(native_trees, "ENABLED", request.param)
    clear_scope_facts()
    yield
    clear_scope_facts()


@pytest.fixture(params=[True, False], ids=["rust_scopes", "python_scopes"])
def both_scope_walks(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> Generator[None, None, None]:
    yield from _toggle_native_walk(
        request,
        monkeypatch,
        native_trees.scope_bridge,
        "cgr_graph_rs without the scope walks is installed",
    )


@pytest.fixture(params=[True, False], ids=["rust_interface", "python_interface"])
def both_interface_walks(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> Generator[None, None, None]:
    yield from _toggle_native_walk(
        request,
        monkeypatch,
        native_trees.interface_bridge,
        "cgr_graph_rs without the interface fingerprint is installed",
    )


@pytest.fixture(params=[True, False], ids=["rust_aliases", "python_aliases"])
def both_alias_walks(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> Generator[None, None, None]:
    yield from _toggle_native_walk(
        request,
        monkeypatch,
        native_trees.alias_bridge,
        "cgr_graph_rs without the alias walk is installed",
    )


@pytest.fixture(params=[True, False], ids=["rust_callables", "python_callables"])
def both_callable_scans(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> Generator[None, None, None]:
    yield from _toggle_native_walk(
        request,
        monkeypatch,
        native_trees.callable_bridge,
        "cgr_graph_rs without the callable-parameter scan is installed",
    )


@pytest.fixture(autouse=True)
def _disable_stack_autostart() -> Generator[None, None, None]:
    from unittest.mock import patch

    with patch("codebase_rag.cli._maybe_start_stack"):
        yield


@functools.cache
def _unavailable_grammars() -> frozenset[rag_cs.SupportedLanguage]:
    # Probed once per process: `lang in parsers` makes the lazy store attempt
    # the load, so this is the authoritative "installed or not" answer.
    parsers, _queries = load_parsers()
    return frozenset(lang for lang in LANGUAGE_SPECS if lang not in parsers)


def _grammars_missing_for(updater: GraphUpdater) -> frozenset[rag_cs.SupportedLanguage]:
    unavailable = _unavailable_grammars()
    if not unavailable:
        return unavailable
    # Same discovery-before-walk ordering as run() itself: generated-source
    # roots are carved out of the build-dir prune only once registered, and
    # the registration is recomputed per run, so doing it here is idempotent.
    updater._register_generated_sources()
    # The updater's own eligibility walk, not a raw rglob: a file the run
    # would ignore anyway (node_modules, exclusions, hidden dirs) must not
    # gate the test on its language's grammar.
    # The probe is the harness's, not the run's: what the walk logs (each
    # skipped symlink and their summary, issue #2451) belongs to the run, and
    # so does the frame's plan check, which counts and compares each run's
    # walk. A project run's files are therefore Python's walk taken directly,
    # the plan `_collect_eligible_files` hands the check, not the check itself.
    logger.disable(GraphUpdater.__module__)
    try:
        if updater._single_file is not None:
            files = [path for path, _rel_path in updater._collect_eligible_files()]
        else:
            plan = engine_frame.python_file_plan(
                updater.repo_path, updater.exclude_paths, updater.unignore_paths
            )
            files = [engine_frame.file_path(file) for file in plan.files]
    finally:
        logger.enable(GraphUpdater.__module__)
    return frozenset(
        language
        for path in files
        if (language := get_language_for_extension(path.suffix)) is not None
        and language in unavailable
    )


@pytest.fixture(autouse=True)
def _skip_when_grammar_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Skip, not fail, when the test repo needs an uninstalled grammar (#1371).

    A base install (no `treesitter-full` extra) ships only the Python grammar.
    The updater silently ignores files whose parser is missing, so every
    grammar-dependent test failed downstream on an empty graph instead of
    skipping. Wrapped around `GraphUpdater.run` like the pass-failure gate
    above: on a full install `_unavailable_grammars()` is empty and this is a
    no-op, so CI behavior is unchanged; on a base install any run over a repo
    that contains files of a missing language becomes a skip with the same
    reason `create_and_run_updater`'s explicit `skip_if_missing` uses.
    """
    original_run = GraphUpdater.run

    def run_or_skip_missing_grammars(self: GraphUpdater, force: bool = False) -> None:
        missing = _grammars_missing_for(self)
        if missing:
            names = ", ".join(sorted(str(lang.value) for lang in missing))
            pytest.skip(f"{names} parser not available")
        original_run(self, force)

    monkeypatch.setattr(GraphUpdater, "run", run_or_skip_missing_grammars)


@pytest.fixture(autouse=True)
def _skip_on_missing_grammar_lookup(monkeypatch: pytest.MonkeyPatch) -> None:
    """Turn a lookup of an uninstalled grammar into a skip (#1371).

    Tests that grab a parser directly (`parsers[lang]`, `queries[lang]`, or
    `.get(lang)` followed by use) fail with KeyError or AttributeError on a
    base install. The lookup itself is the exact moment the missing optional
    dependency is discovered, so it becomes the skip point. Only languages the
    store genuinely cannot load are affected; on a full install the wrapper
    re-raises and nothing changes.
    """
    from codebase_rag import parser_loader

    # Primed before the patch goes on: the availability probe itself walks the
    # views with `in`, whose Mapping default routes through __getitem__, so
    # probing from inside the wrapper would recurse forever.
    unavailable = _unavailable_grammars()
    original_getitem = parser_loader._LazyLanguageView.__getitem__

    def getitem_or_skip(
        self: parser_loader._LazyLanguageView, lang_name: rag_cs.SupportedLanguage
    ) -> object:
        try:
            return original_getitem(self, lang_name)
        except KeyError:
            if lang_name in LANGUAGE_SPECS and lang_name in unavailable:
                pytest.skip(f"{lang_name} parser not available")
            raise

    monkeypatch.setattr(parser_loader._LazyLanguageView, "__getitem__", getitem_or_skip)


@pytest.fixture(autouse=True)
def _pin_csharp_frontend_treesitter(monkeypatch: pytest.MonkeyPatch) -> None:
    # The shipped default is AUTO (hybrid wherever dotnet exists), which would
    # run a real MSBuild workspace load in any unit test whose fixture carries
    # a .csproj. Tests pin pure tree-sitter and opt into Roslyn explicitly.
    from codebase_rag import constants as cs
    from codebase_rag.config import settings

    monkeypatch.setattr(settings, "CSHARP_FRONTEND", cs.CSharpFrontend.TREESITTER)


@pytest.fixture(autouse=True)
def _forget_toolchain_probe_answers(monkeypatch: pytest.MonkeyPatch) -> None:
    # The parser fingerprint remembers each toolchain's version answer for the
    # life of the process, so one test's real or scripted `go version` would
    # answer the next test's probe in the same worker. Each test starts as a
    # new process does, remembering nothing.
    from codebase_rag import parser_fingerprint

    monkeypatch.setattr(parser_fingerprint, "_PROBE_ANSWERS", {})


def _isolate_setting(
    patch: pytest.MonkeyPatch,
    name: str,
    value: str | Path | bool | None,
    *,
    exported: bool = True,
) -> None:
    """`value` for setting `name`, in `settings` and in the environment.

    Exported as well: a `cgr`, script or pytest a test starts reads its
    settings from the environment, not from this process's `settings`, and
    the environment holds the developer's own, `.env` merged in at import
    (PR #3809 review). Settings match a name in any case, so every spelling
    goes; None, or `exported=False`, leaves the name unset, for its default.
    """
    patch.setattr(cgr_config.settings, name, value)
    for spelling in [key for key in os.environ if key.upper() == name]:
        patch.delenv(spelling)
    if exported and value is not None:
        patch.setenv(name, str(value))


def _isolate_vector_stores(
    patch: pytest.MonkeyPatch, factory: pytest.TempPathFactory
) -> None:
    # Tests must never touch the developer's real vector store: a clean-path
    # test would purge it for real, and parallel xdist workers would collide
    # on its file lock. A developer .env sets QDRANT_URL to the live daemon
    # stack, and URL mode never reads QDRANT_DB_PATH, so the URL must be
    # cleared too or the purge lands on the live server.
    _isolate_setting(patch, "QDRANT_URL", None)
    _isolate_setting(patch, "QDRANT_API_KEY", None)
    _isolate_setting(patch, "QDRANT_ALLOW_INSECURE_API_KEY", False)
    _isolate_setting(patch, "QDRANT_DB_PATH", str(factory.mktemp("qdrant-iso")))
    # Unset in the environment, not exported: pymilvus reads MILVUS_URI when
    # imported and refuses a file path there. A child gets the default, a
    # file in its own working directory.
    _isolate_setting(
        patch,
        "MILVUS_URI",
        str(factory.mktemp("milvus-iso") / "milvus.db"),
        exported=False,
    )
    # Unset it already lands under the isolated CGR_HOME; a developer .env
    # that sets it would not.
    _isolate_setting(
        patch,
        "SQLITE_VECTOR_PATH",
        factory.mktemp("sqlite-vec-iso") / "vectors.sqlite",
    )


def _isolate_home(patch: pytest.MonkeyPatch, factory: pytest.TempPathFactory) -> Path:
    home = factory.mktemp("cgr-home-iso")
    _isolate_setting(patch, rag_cs.ENV_CGR_HOME, home)
    # The trust store's home when the working directory's `.env` sets
    # CGR_HOME (`_trust_store`): the user's own, read at import.
    patch.setattr(cgr_config, "_DEFAULT_CGR_HOME", home)
    return home


def _isolate_jedi_cache(
    patch: pytest.MonkeyPatch, factory: pytest.TempPathFactory
) -> None:
    # parso saves typeshed pickles in place (`open(..., "wb")`), so concurrent
    # xdist workers and nested pytest subprocesses sharing the user cache race
    # each other (`EOFError`) and silently degrade Jedi to heuristics.
    try:
        import jedi
    except ImportError:
        return
    patch.setattr(
        jedi.settings, "cache_directory", str(factory.mktemp("jedi-cache-iso"))
    )


@pytest.hookimpl(trylast=True)
def pytest_configure(config: pytest.Config) -> None:
    """CGR_HOME, vector stores, and Jedi cache isolated for the session (#3808).

    The fixtures below give each test its own, but they are function-scoped,
    so collection and every module- and session-scoped fixture ran on the
    real ones: an index made there left its checkout state in the user's
    `~/.cgr/state`. Set here, the session's are in place before collection,
    in every process of the run, xdist workers included. Last, so pytest's
    temporary root, which they are made under, is configured.
    """
    patch = pytest.MonkeyPatch()
    config.add_cleanup(patch.undo)
    factory: pytest.TempPathFactory = config._tmp_path_factory
    _isolate_vector_stores(patch, factory)
    _isolate_home(patch, factory)
    _isolate_jedi_cache(patch, factory)
    # Even a shared module fixture may index TypeScript. Compiler tests
    # select their own pinned installation without running npm in the suite.
    _isolate_setting(patch, rag_cs.SETTING_TS_FRONTEND, rag_cs.TsFrontend.TREESITTER)


@pytest.fixture(autouse=True)
def _isolate_vector_store(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolate_vector_stores(monkeypatch, tmp_path_factory)


@pytest.fixture(autouse=True)
def _pin_graph_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    # The suite's graph fakes model Memgraph -- a patched mgclient, Memgraph
    # DDL, Memgraph plan rows -- and predate the embedded default (issue
    # #386), so they keep that backend, whatever a developer's .env says.
    # The embedded engine's tests choose it explicitly.
    from codebase_rag.config import settings
    from codebase_rag.graph_dialects import DIALECT_MEMGRAPH

    monkeypatch.setattr(settings, "GRAPH_BACKEND", DIALECT_MEMGRAPH)


@pytest.fixture(autouse=True)
def _pin_vector_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    # Likewise the vector fakes model Qdrant and predate the `sqlite` default,
    # so they keep that backend; the other backends' tests choose theirs.
    from codebase_rag.config import settings
    from codebase_rag.constants import VectorStoreBackend

    monkeypatch.setattr(settings, "VECTOR_STORE_BACKEND", VectorStoreBackend.QDRANT)


@pytest.fixture(autouse=True)
def _isolate_cgr_home(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> Path:
    return _isolate_home(monkeypatch, tmp_path_factory)


@pytest.fixture
def cgr_checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A code-graph-rag checkout the grammar loader runs from, under tmp_path.

    The loader reads submodule grammars from cgr's own checkout only, so a
    test that plants one does it here, not in the working directory.
    """
    root = tmp_path / "cgr-checkout"
    package = root / "codebase_rag"
    package.mkdir(parents=True)
    (package / "language_spec.py").write_text("LANGUAGE_SPECS = {}\n", encoding="utf-8")
    (root / ".git").mkdir()
    (root / "pyproject.toml").write_text(
        f'[project]\nname = "{rag_cs.PACKAGE_NAME}"\n', encoding="utf-8"
    )
    monkeypatch.setattr(
        "codebase_rag.parser_loader._package_dir", lambda: package, raising=False
    )
    return root


def shared_session_dir(tmp_path_factory: pytest.TempPathFactory, name: str) -> Path:
    """A directory every xdist worker of this test session shares (the
    session's own base temp without xdist)."""
    base = tmp_path_factory.getbasetemp()
    shared = (base.parent if os.environ.get("PYTEST_XDIST_WORKER") else base) / name
    shared.mkdir(exist_ok=True)
    return shared


@pytest.fixture(scope="session")
def _shared_go_helper_cache(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return shared_session_dir(tmp_path_factory, "go-helper-shared")


@pytest.fixture
def one_go_helper_per_session(
    _shared_go_helper_cache: Path, monkeypatch: pytest.MonkeyPatch
) -> Path:
    """The go/types helper built once per test session, shared by every xdist
    worker (its build takes a lock), for the tests that use it: each test's
    fresh CGR_HOME (above) made each one rebuild it, a `go env`, a `go build`
    and a link apiece, slowest on Windows. Tests of the helper's own build
    and cache keep their isolation by not using this."""
    from codebase_rag.parsers.go_frontend import frontend
    from codebase_rag.tests.fake_go_toolchain import share_go_helper_cache

    monkeypatch.setattr(frontend, "_cache_dir", lambda: _shared_go_helper_cache)
    share_go_helper_cache(_shared_go_helper_cache)
    return _shared_go_helper_cache


# The parser fingerprint's inputs from the environment, once read: each
# tool's version by (executable, argument), and the grammar packages.
_TOOL_VERSIONS: dict[tuple[str, str], str] = {}
_GRAMMAR_VERSIONS: list[list[str]] = []


@pytest.fixture
def no_engine_preview(monkeypatch: pytest.MonkeyPatch) -> None:
    """No language previewed on Rust (`index_engine.PREVIEW` empty), for a
    test of what this build runs without one: a session run with the plugin's
    `--engine-preview` sets one before any test. Its own comes back after."""
    from codebase_rag import index_engine

    monkeypatch.setattr(index_engine, "PREVIEW", frozenset())


@pytest.fixture
def engine_lists_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    """A build whose engine indexes no language (`Engine.languages()` empty),
    as every build was before phase 3's step 10 listed Go: for a test of
    what cgr does with a language the Rust engine cannot index, which every
    language but Go still is."""
    from codebase_rag import engine_frame

    monkeypatch.setattr(engine_frame, "engine_languages", frozenset)


@pytest.fixture
def fingerprint_inputs_once_per_session(monkeypatch: pytest.MonkeyPatch) -> None:
    """What the parser fingerprint reads from the environment, read once per
    test session (per xdist worker) for the tests that use this, which index
    many small repositories. Each index asked every tool's version again,
    since the probe's key holds the repository's directory and pin files
    (`go version` a process apiece, slowest on Windows), and read every
    installed distribution's metadata for the grammar packages' versions
    (about 0.2 s an index). Nothing installs a tool or a grammar in a
    session, and none of their repositories pins a toolchain, so every
    answer is the same. Tests of the fingerprint itself read afresh by not
    using this."""
    from codebase_rag import parser_fingerprint

    probe = parser_fingerprint._probe_version
    grammars = parser_fingerprint._grammar_versions

    def tool_version(
        executable: str,
        argument: str,
        cwd: Path | None = None,
        state_dir: Path | None = None,
    ) -> str:
        key = (executable, argument)
        if key not in _TOOL_VERSIONS:
            _TOOL_VERSIONS[key] = probe(executable, argument, cwd, state_dir)
        return _TOOL_VERSIONS[key]

    def grammar_versions() -> list[str]:
        if not _GRAMMAR_VERSIONS:
            _GRAMMAR_VERSIONS.append(grammars())
        return list(_GRAMMAR_VERSIONS[0])

    monkeypatch.setattr(parser_fingerprint, "_probe_version", tool_version)
    monkeypatch.setattr(parser_fingerprint, "_grammar_versions", grammar_versions)


# What `shutil.rmtree` passes to `onexc` besides the removals. None of these
# can be re-called with a single path argument: `os.open` needs `flags`,
# `os.close` needs a descriptor, and `os.path.islink`/`os.scandir`/`os.lstat`
# are queries that remove nothing (#1622).
_NON_REMOVAL_FUNCS = frozenset(
    {os.scandir, os.open, os.lstat, os.close, os.path.islink}
)


def _clear_readonly(
    func: Any, path: Any, _exc: BaseException, _attempted: set[str] | None = None
) -> None:
    """Retry a failed removal after clearing the read-only bit.

    On Windows `os.unlink` refuses a read-only file outright, so a tree
    containing one cannot be removed; POSIX only needs write permission on
    the containing DIRECTORY, which is why this never fires there. Git sets
    that bit on every loose object it writes, so any fixture that runs
    `git init` inside the temp repo leaves `.git/objects/**` unremovable
    (issue #1586).

    The mode is ADDED to the existing bits rather than replacing them.
    `chmod(path, S_IWRITE)` sets the mode to exactly `0o200`, which on a
    DIRECTORY strips the search bit and makes it permanently untraversable --
    so a removal that failed for any other reason leaves behind a tree nobody
    can delete, turning a recoverable error into a permanent one. That is the
    opposite of this handler's purpose, and it bites on POSIX, where the
    read-only case it exists for cannot even occur.

    A path that VANISHED between the walk and the removal has already reached
    the state the teardown wanted, so it is not an error to recover from. Git
    runs background maintenance after `git commit` -- `git commit` spawns
    `git maintenance run --auto --quiet --detach`, `git init` spawns nothing
    (verified under `GIT_TRACE=1`, git 2.47.1) -- and that deletes its own
    `.git/objects/maintenance.lock` asynchronously, so `rmtree` can list the
    entry and find it gone by the time it unlinks -- a TOCTOU that surfaced
    only under `pytest-xdist` on a CI runner, never on a developer machine.
    """
    # A symlink has no mode of its own worth clearing, and every stat/chmod
    # here FOLLOWS it: on a DANGLING link `os.stat` raises FileNotFoundError
    # and the early return leaves the link in place, abandoning a removal the
    # handler was asked to perform. On POSIX that costs nothing end-to-end
    # (rmtree unlinks a dangling link unaided in a writable parent, and where
    # it cannot the blocker is the parent's mode, not the link); the rescued
    # platform is WINDOWS, where `os.unlink` refuses the link outright and the
    # handler is the only removal path, so rmtree then fails on the parent.
    # See the SCOPE block in test_temp_repo_readonly_cleanup.py. `os.lstat`
    # alone does not fix it -- `os.chmod` follows links too, and
    # `follow_symlinks=False` is unsupported for chmod on LINUX, one of the
    # three unit-matrix platforms and the one this handler must survive.
    # CPython is built without `lchmod` there (configure.ac forces it off for
    # every Linux build: "Linux disallows changing the mode of symbolic links.
    # Some libc implementations have a stub lchmod implementation that always
    # returns an error." -- the kernel restriction is the reason; the stub is a
    # secondary note and names no libc), and `os.py` gates chmod's entry into
    # `os.supports_follow_symlinks` on HAVE_LCHMOD alone -- the HAVE_FCHMODAT
    # line is deliberately commented out -- so the capability is absent from
    # the support set -- advisory metadata about the build, not enforcement.
    # Absent from the SET is not refused at the CALL: HAVE_FCHMODAT *is*
    # defined on Linux, so posixmodule.c (v3.12.3) compiles out its early
    # `follow_symlinks_specified` guard at :3348, the call reaches
    # `fchmodat(AT_SYMLINK_NOFOLLOW)` at :3400, and NotImplementedError comes
    # only from ENOTSUP/EOPNOTSUPP there (:3408) -- i.e. on a link. The refusal
    # is FILE-TYPE dependent, not platform dependent. Measured on Ubuntu/glibc
    # 2.39, x86_64, CPython 3.12.3 and 3.12.13 (musl not measured): HAVE_LCHMOD
    # 0, `os.chmod not in os.supports_follow_symlinks`, `follow_symlinks=False`
    # SUCCEEDS on a regular file and raises NotImplementedError("chmod:
    # follow_symlinks unavailable on this platform") on a dangling link. macOS
    # 3.12.7 is the mirror image: chmod IS in the set and both cases succeed.
    #
    # The set IS readable at runtime, so the skip is a deliberate choice rather
    # than a workaround for an undetectable gap -- but branching on it would be
    # branching on the wrong thing, since it does not predict the call.
    # It also matters that NotImplementedError is a RuntimeError, NOT an
    # OSError -- the `except FileNotFoundError` below would not catch it, so
    # taking the chmod route would raise straight out of teardown on the Linux
    # CI runners (the unit matrix also runs Windows and macOS, where it would
    # not). Skipping the mode work is the portable answer.
    # On Windows `os.path.islink` is true for both symlink kinds, so this keeps
    # the handler platform-independent rather than trading one for another.
    # Scoped to one top-level `rmtree`, not module-level: a module-level set
    # would never be cleared and would suppress a legitimate second attempt on
    # the same path in a later test. `functools.partial` carries it into the
    # recursive call below.
    if _attempted is None:
        _attempted = set()
    path_key = os.fspath(path)

    if _is_link_or_junction(path):
        # Same vanished-path tolerance as the non-link path below: the link or
        # junction can be gone by the time this retry runs, and that is the
        # state the teardown wanted. Without this the link branch would raise
        # out of teardown for a case every other branch tolerates, and without
        # `isjunction` `os.chmod` would follow a Windows junction to its target.
        try:
            func(path)
        except FileNotFoundError:
            pass
        return
    try:
        mode = os.stat(path).st_mode
    except FileNotFoundError:
        return
    except OSError:
        mode = 0
    try:
        # S_IREAD as well as S_IEXEC on a directory: EXECUTE makes it
        # traversable, READ makes it listable, and a removal needs both.
        # Without READ a 0o000 directory becomes 0o300, which `rmtree` can
        # enter but not enumerate, so the retry fails on the same directory
        # this handler just "fixed" (#1622). Pytest's own `chmod_rw` adds
        # S_IRUSR|S_IWUSR and no S_IXUSR, so it cannot repair that either.
        extra = stat.S_IREAD | stat.S_IEXEC if os.path.isdir(path) else 0
        os.chmod(path, mode | stat.S_IWRITE | extra)
        # `func` is not always a one-argument removal, and the cases need
        # different handling (#1622).
        #
        # The discriminator names the callables that must NOT be re-called
        # with a bare path, and retries everything else. `rmtree` passes
        # `os.scandir`, `os.open`, `os.lstat`, `os.close` and
        # `os.path.islink` besides the removals, and each is wrong to call
        # differently: `os.open` wants `flags` and `os.close` wants a
        # descriptor (both raise TypeError out of teardown), while
        # `os.path.islink` is a pure query that removes nothing while looking
        # like a successful retry.
        #
        # Named exclusions rather than an `(os.unlink, os.rmdir)` whitelist
        # because callers legitimately pass their own removal callable -- the
        # handler's own tests pass `retried.append` and bare lambdas, and a
        # whitelist silently skips the retry for every one of them, which is
        # the same "looks like a retry, removes nothing" failure this branch
        # exists to stop.
        if func not in _NON_REMOVAL_FUNCS:
            func(path)
        elif os.path.isdir(path) and path_key not in _attempted:
            # A LISTING failed. `rmtree` does NOT retry this directory after
            # the handler returns -- it abandons the subtree, so the parent's
            # `rmdir` then fails "Directory not empty" and nothing revisits
            # the children. Recursing is what removes them.
            #
            # Guarded by `_attempted`: the recursive call re-enters this
            # handler for the SAME path whenever a child cannot be removed
            # (an immutable file, a read-only mount), and without the guard
            # that is unbounded recursion ending in `RecursionError` raised
            # from inside teardown -- strictly harder to attribute than the
            # underlying `PermissionError`. Seen once, the path is left to
            # report its own error.
            _attempted.add(path_key)
            shutil.rmtree(
                path,
                onexc=functools.partial(_clear_readonly, _attempted=_attempted),
            )
    except FileNotFoundError:
        return


def _is_link_or_junction(path: str | os.PathLike[str]) -> bool:
    return os.path.islink(path) or os.path.isjunction(path)


def _walk_real_tree(
    root: Path,
    *,
    onerror: Callable[[OSError], None] | None = None,
) -> Iterator[tuple[str, list[str], list[str]]]:
    """Top-down `os.walk(root, followlinks=False)` entering no Windows junction.

    `os.walk(..., followlinks=False)` skips symlinks via `os.path.islink`, which
    is False for a Windows directory junction. A test creating a junction loop
    under `tmp_path` (issue #3740) would otherwise send teardown into an
    unbounded walk, and a junction pointing outside `tmp_path` would have its
    target's permissions modified.
    """
    for dirpath, dirnames, filenames in os.walk(
        root, topdown=True, followlinks=False, onerror=onerror
    ):
        dirnames[:] = [
            name
            for name in dirnames
            if not os.path.isjunction(os.path.join(dirpath, name))
        ]
        yield dirpath, dirnames, filenames


def _widen_path(target: str) -> None:
    if _is_link_or_junction(target):
        return
    try:
        mode = os.stat(target).st_mode
        # A directory needs READ to be listed as well as EXECUTE to be
        # entered: at 0o300 it is traversable but `os.walk` still cannot
        # enumerate it, so its children stay unreachable and unremovable.
        extra = stat.S_IREAD | stat.S_IEXEC if os.path.isdir(target) else 0
        os.chmod(target, mode | stat.S_IWRITE | extra)
    except (FileNotFoundError, NotADirectoryError):
        return
    except OSError:
        # A mode we cannot widen is not worth failing teardown over: the
        # removal that follows reports the real problem.
        return


def _widen_tree_dirs(
    root: Path, *, onerror: Callable[[OSError], None] | None = None
) -> None:
    for dirpath, dirnames, _filenames in _walk_real_tree(root, onerror=onerror):
        _widen_path(dirpath)
        for name in dirnames:
            _widen_path(os.path.join(dirpath, name))


def _make_tmp_path_removable(root: Path) -> None:
    """Add the owner write bit to everything under `root`, bottom-up.

    `_clear_readonly` rescues fixtures that tear themselves down through it.
    Nothing rescues a test that runs `git init` under a bare `tmp_path` and
    leaves the tree to pytest's own retention cleanup, which is what the
    sweep on issue #1622 found in five places. Git writes loose objects
    read-only, so on Windows that tree cannot be removed; pytest keeps the
    last few basetemps and collects them in a LATER session with errors
    ignored, so the failure never lands on the test that created it.

    This runs for every test, so it must be cheap and total: it walks only
    the test's own `tmp_path` (usually absent or tiny) and never raises.

    Three constraints inherited from `_clear_readonly`, each load-bearing:

    * The bit is ADDED to the existing mode, never assigned. `chmod(p, 0o200)`
      sets a DIRECTORY untraversable for good, turning a recoverable state
      into a permanent one.
    * Symlinks and Windows directory junctions are skipped. `os.chmod` follows
      both, `follow_symlinks` is unsupported for chmod on Linux, and `os.walk`
      with `followlinks=False` still enters junctions (issue #3740).
    * A path that vanishes mid-walk is already in the state teardown wanted;
      git's background maintenance deletes its own lock asynchronously.
    """
    if _is_link_or_junction(root) or not root.exists():
        return

    # The root FIRST: every walk below has to list it, so a restrictive mode
    # on `tmp_path` itself blocks all of them and the retry re-walks a root
    # that is still unreadable. Fixing it last cannot help the passes that
    # already failed.
    _widen_path(str(root))
    # Then top-down, widening each directory as it ARRIVES rather than its
    # children afterwards. `os.walk` is lazy and lists a directory when it
    # yields it, so fixing a mode on arrival fixes it before the listing for
    # the level below. Bottom-up would fix only the ORDER of widening, never
    # the reachability the listing itself needs.
    #
    # `dirnames` as well as `dirpath`, because a directory at mode 0o000 is
    # never YIELDED at all -- `os.walk` raises while listing it and skips it
    # silently -- so its name in its PARENT's listing is the only handle on
    # it. `onerror` collects what would otherwise be swallowed, turning a
    # silently empty subtree into a signal.
    walk_errors: list[OSError] = []
    _widen_tree_dirs(root, onerror=walk_errors.append)
    if walk_errors:
        # A listing failed before its mode was fixed; the modes are fixed now,
        # so a second walk reaches what the first could not. Bounded at one
        # retry: anything still unlistable is a genuine failure, and the
        # removal that follows reports it rather than this helper looping.
        _widen_tree_dirs(root)
    # Finally the files, bottom-up, now that every directory holding one can
    # actually be listed. Collected top-down via `_walk_real_tree` and reversed
    # because `os.walk(..., topdown=False)` enters junctions before yielding
    # them, where pruning `dirnames` has no effect.
    for dirpath, dirnames, filenames in reversed(list(_walk_real_tree(root))):
        for name in (*filenames, *dirnames):
            _widen_path(os.path.join(dirpath, name))


@pytest.fixture(autouse=True)
def _tmp_path_stays_removable(request: pytest.FixtureRequest) -> Generator[None]:
    """Leave no read-only object behind for pytest's cleanup to trip over.

    Autouse and keyed on whether the test actually asked for `tmp_path`, so a
    test that never used one does no work. This is the DEFAULT the issue asks
    for: `git_repo` covers the fixtures that opt in, and this covers the ones
    that build a repository by hand, including ones not yet written.
    """
    # Resolved BEFORE the yield: after the test, `tmp_path` may already be
    # torn down and `getfixturevalue` then raises rather than returning it.
    # Requesting it here does not create one for a test that never asked --
    # the membership check gates that -- so an unrelated test still does no
    # filesystem work.
    root = (
        request.getfixturevalue("tmp_path")
        if "tmp_path" in request.fixturenames
        else None
    )
    yield
    if root is not None:
        _make_tmp_path_removable(root)


_FANOUT_DIR = re.compile(r"[0-9a-f]{2}")
# 38 hex for sha1 object names, 62 for sha256; the leading two hex chars are
# the fanout directory, so a basename is the remaining 38 or 62. Fixtures
# here pin sha1, but the helper must not silently discard a sha256 repo.
_LOOSE_OBJECT = re.compile(r"[0-9a-f]{38}|[0-9a-f]{62}")


def collect_loose_objects(repo: Path) -> tuple[list[str], list[int]]:
    """Return the loose objects under `repo`, and which of them are read-only.

    Counts ONLY `objects/<2 hex>/<38 or 62 hex>` (sha1 or sha256 basenames).
    Everything else under `objects/` is a different kind of file, and several
    are mode 444: `pack/*.pack`, `*.idx`, `*.rev`, `commit-graph`. Walking all
    of `objects/` would let those satisfy a "git wrote read-only loose
    objects" assertion with zero loose objects present -- the exact state such
    an assertion exists to reject. Git only packs at `gc.auto` (6700) loose
    objects, so the fixture cannot reach that today, but the guard must not
    depend on that staying true.
    Shared by every test that asserts on git's loose objects (issue #1652):
    a scan of all of `objects/` in test_temp_repo_readonly_cleanup passed on
    pack files alone.
    `test_the_loose_object_filter_rejects_a_packed_repo` pins the packed
    difference; `test_the_loose_object_filter_accepts_a_sha256_repo` pins the
    62-hex branch, which the sha1 pins in every other fixture would otherwise
    leave uncovered.

    Modes are read AT LISTING TIME, one `lstat` per entry, never a second
    pass. `git commit` spawns `git maintenance run --auto --quiet --detach`,
    which deletes its own `.git/objects/maintenance.lock` asynchronously, so a
    list-then-stat pair races it: the entry is listed and gone by the time the
    stat runs. That is the TOCTOU `_clear_readonly` documents, and it failed
    exactly once, on macos/3.13 under xdist (#1622). A vanished entry is
    skipped rather than tolerated after the fact: it cannot be the read-only
    loose object callers assert on, because a loose object is permanent for
    the life of the repo while the lock is transient.
    """
    listed: list[str] = []
    readonly_modes: list[int] = []
    for dirpath, _dirs, _files in os.walk(repo / ".git" / "objects"):
        if not _FANOUT_DIR.fullmatch(os.path.basename(dirpath)):
            continue
        with os.scandir(dirpath) as entries:
            for entry in entries:
                if not entry.is_file(follow_symlinks=False):
                    continue
                if not _LOOSE_OBJECT.fullmatch(entry.name):
                    continue
                try:
                    mode = entry.stat(follow_symlinks=False).st_mode
                except FileNotFoundError:
                    continue
                listed.append(entry.name)
                if not mode & stat.S_IWUSR:
                    readonly_modes.append(mode)
    return listed, readonly_modes


def force_mtime_after_cache(repo: Path, source: Path) -> None:
    """Put `source` on a strictly later tick than the hash cache file.

    An incremental run only re-hashes a cached file whose mtime is strictly
    greater than the cache file's own (`if file_mtime <= cache_mtime`), so a
    rewrite that lands on the same filesystem tick as the cache written by the
    preceding run is SKIPPED and the run under test never reaches the code the
    test is about. Since #1615 the cache file is restamped back to the instant
    observed before the previous run's hashing loop, so on a fine-grained clock
    the two differ by that run's own hashing and later passes; on a coarse one
    they can still collide, which is why this failed on Windows py3.12.
    Stating the precondition removes the dependency on clock resolution.

    Shared by every test that rewrites a cached source right after a run and
    needs the rewrite re-hashed (issue #1640); the margin such a test gets
    otherwise is whatever the preceding run happened to cost.
    """
    cache_mtime = state_file(repo, rag_cs.HASH_CACHE_FILENAME).stat().st_mtime
    # Read back and advance until the STORED stamp is strictly later: a
    # filesystem with coarse mtime resolution can round the requested value
    # onto the cache's own tick, which is the collision this exists to
    # remove (CodeRabbit, #1743).
    stamp = cache_mtime + 1.0
    for _ in range(8):
        os.utime(source, (stamp, stamp))
        if source.stat().st_mtime > cache_mtime:
            return
        stamp += 1.0
    raise AssertionError(
        f"could not stamp {source} later than the hash cache ({cache_mtime})"
    )


def git_env(**overrides: str) -> dict[str, str]:
    """A Git environment with every inherited `GIT_*` routing variable gone.

    `{**os.environ, ...}` is not enough. An inherited `GIT_DIR`,
    `GIT_WORK_TREE`, `GIT_INDEX_FILE` or `GIT_OBJECT_DIRECTORY` redirects a
    `git init` away from the directory it names, so the repo under test is
    never built where the test looks for it -- and `git init` still exits 0,
    so `check=True` does not catch it. The caller is then handed a path with
    no `.git` at all, or object counts describing some other repository. A
    test asserting an object is ABSENT passes vacuously that way, which is
    why this is stripped rather than merely overridden.

    Dropping the whole prefix rather than a listed few keeps that true for
    routing variables not enumerated here (#1648 review).
    """
    return {k: v for k, v in os.environ.items() if not k.startswith("GIT_")} | dict(
        overrides
    )


@pytest.fixture
def git_repo(tmp_path: Path) -> Generator[Path, None, None]:
    """A real git repository under `tmp_path`, torn down safely.

    Prefer this over calling `git init` by hand: teardown goes through
    `_clear_readonly`, so the read-only loose objects git writes cannot
    strand the tree on Windows (issue #1622).
    """
    repo = tmp_path / "repo"
    repo.mkdir()
    env = git_env(
        GIT_CONFIG_GLOBAL=str(tmp_path / "gitconfig-absent"),
        GIT_CONFIG_SYSTEM=str(tmp_path / "gitconfig-absent"),
        # Pinned for the same reason the config files are neutralised: the
        # env is inherited, and an ambient GIT_DEFAULT_HASH=sha256 would give
        # 62-hex loose-object basenames instead of 38-hex, changing what
        # callers see.
        GIT_DEFAULT_HASH="sha1",
    )
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True, env=env)
    yield repo
    shutil.rmtree(repo, onexc=_clear_readonly, ignore_errors=False)


@pytest.fixture
def temp_repo() -> Generator[Path, None, None]:
    """Creates a temporary repository path for a test and cleans up afterward."""
    temp_dir = tempfile.mkdtemp()
    yield Path(temp_dir)
    # `onexc` rather than a bare rmtree: see `_clear_readonly`. Teardown
    # failures surface as an ERROR on a test that already passed, which is
    # why this is worth handling here rather than per fixture -- `temp_repo`
    # is used by 327 test modules and any of them may write a read-only file.
    shutil.rmtree(temp_dir, onexc=_clear_readonly)


class _MockIngestor:
    _TRACKED = (
        "fetch_all",
        "execute_write",
        "ensure_node_batch",
        "ensure_relationship_batch",
        "flush_all",
    )

    def __init__(self) -> None:
        self.fetch_all = MagicMock()
        self.execute_write = MagicMock()
        self.ensure_node_batch = MagicMock()
        self.ensure_relationship_batch = MagicMock()
        self.flush_all = MagicMock()
        self._fallback = MagicMock()

    def reset_mock(self) -> None:
        for name in (*self._TRACKED, "_fallback"):
            getattr(self, name).reset_mock()

    @property
    def method_calls(self) -> list:
        result = []
        for name in self._TRACKED:
            mock_attr = self.__dict__[name]
            for c in mock_attr.call_args_list:
                result.append(getattr(call, name)(*c.args, **c.kwargs))
        result.extend(self._fallback.method_calls)
        return result

    def __getattr__(self, name: str) -> MagicMock:
        return getattr(self._fallback, name)


@pytest.fixture
def mock_ingestor() -> _MockIngestor:
    return _MockIngestor()


# Mode bits bind only a non-root user on POSIX: root enters a mode-000
# folder anyway, and Windows ignores the bits.
needs_binding_permissions = pytest.mark.skipif(
    sys.platform == rag_cs.PLATFORM_WINDOWS or os.geteuid() == 0,
    reason="needs POSIX permissions that bind the user running the tests",
)


@contextmanager
def entry_denied(directory: Path) -> Iterator[None]:
    """Hold `directory` at mode 000: its parent lists it, nothing in it is reached.

    A folder cgr may not enter (issue #3748). The mode is restored on the
    way out, so the fixture that made the folder can remove it.
    """
    directory.chmod(0o000)
    try:
        yield
    finally:
        directory.chmod(0o755)


def run_updater(
    repo_path: Path, mock_ingestor: MagicMock, skip_if_missing: str | None = None
) -> None:
    create_and_run_updater(repo_path, mock_ingestor, skip_if_missing)


def create_and_run_updater(
    repo_path: Path,
    mock_ingestor: MagicMock,
    skip_if_missing: str | None = None,
    exclude_paths: frozenset[str] | None = None,
    unignore_paths: frozenset[str] | None = None,
    capture: CaptureSelection | None = None,
) -> GraphUpdater:
    parsers, queries = load_parsers()
    if skip_if_missing and skip_if_missing not in parsers:
        pytest.skip(f"{skip_if_missing} parser not available")
    updater = GraphUpdater(
        ingestor=mock_ingestor,
        repo_path=repo_path,
        parsers=parsers,
        queries=queries,
        exclude_paths=exclude_paths,
        unignore_paths=unignore_paths,
        capture=capture,
    )
    # The autouse `_skip_when_grammar_missing` wraps `run` per test, so a
    # module-scoped fixture, set up before it, ran over a repo of a missing
    # grammar on a base install and failed on an empty graph instead of
    # skipping. The check is made here too, where every caller passes.
    if missing := _grammars_missing_for(updater):
        names = ", ".join(sorted(str(lang.value) for lang in missing))
        pytest.skip(f"{names} parser not available")
    updater.run()
    _audit_recorded_graph(mock_ingestor)
    return updater


def _audit_recorded_graph(mock_ingestor: MagicMock) -> None:
    """Structural integrity audit of the recorded batches (issue #646).

    Every test that indexes a fixture also asserts the resulting graph is
    schema-conformant, orphan-free, and free of dangling relationships (issue
    #652: an edge with a phantom endpoint is silently dropped by the
    database). CGR_AUDIT_SWEEP=<file> switches to collect mode, appending
    violations as JSON lines instead of failing.
    """
    nodes = [
        GraphNodeRecord(str(c.args[0]), c.args[1])
        for c in mock_ingestor.ensure_node_batch.call_args_list
    ]
    rels = [
        GraphRelRecord(c.args[0], str(c.args[1]), c.args[2])
        for c in mock_ingestor.ensure_relationship_batch.call_args_list
    ]
    violations = graph_audit.collect_violations(nodes, rels)
    if sweep_path := os.environ.get("CGR_AUDIT_SWEEP"):
        import json

        test_id = os.environ.get("PYTEST_CURRENT_TEST", "")
        with open(sweep_path, "a") as f:
            for v in violations:
                f.write(json.dumps([str(v.check), v.detail, test_id]) + "\n")
        return
    assert not violations, "\n".join(v.detail for v in violations)


def get_relationships(mock_ingestor: MagicMock, rel_type: str) -> list:
    """Extract relationships of a specific type from mock_ingestor calls."""
    return [
        c
        for c in mock_ingestor.ensure_relationship_batch.call_args_list
        if c.args[1] == rel_type
    ]


def get_nodes(mock_ingestor: MagicMock, node_type: str) -> list:
    """Extract nodes of a specific type from mock_ingestor calls."""
    return [
        call
        for call in mock_ingestor.ensure_node_batch.call_args_list
        if call[0][0] == node_type
    ]


def get_qualified_names(calls: list) -> set[str]:
    """Extract qualified names from a list of node calls."""
    return {call[0][1]["qualified_name"] for call in calls}


def get_node_names(mock_ingestor: MagicMock, node_type: str) -> set[str]:
    """Get qualified names of all nodes of a specific type."""
    return get_qualified_names(get_nodes(mock_ingestor, node_type))


@pytest.fixture
def mock_updater(temp_repo: Path, mock_ingestor: MagicMock) -> MagicMock:
    """Provides a mocked GraphUpdater instance with necessary dependencies."""
    parsers, queries = load_parsers()
    mock = MagicMock(spec=GraphUpdater)
    mock.repo_path = temp_repo
    mock.ingestor = mock_ingestor
    mock.parsers = parsers
    mock.queries = queries
    mock.project_name = temp_repo.resolve().name

    mock.factory = MagicMock()
    mock.factory.definition_processor = MagicMock()
    mock.factory.structure_processor = MagicMock()
    mock.factory.structure_processor.structural_elements = {}

    mock_root_node = MagicMock()
    mock.factory.definition_processor.process_file.return_value = (
        mock_root_node,
        "python",
    )

    mock.ast_cache = {}

    return mock


@pytest.fixture(scope="session", autouse=True)
def cleanup_qdrant_client() -> Generator[None, None, None]:
    yield

    vs = sys.modules.get("codebase_rag.vector_store")
    if vs is None:
        return
    try:
        vs.close_vector_store_client()
    except Exception:
        pass


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item: pytest.Item) -> Iterator[None]:
    """Report an unavailable node oracle as a SKIP, not an error (issue #1639).

    A clean checkout cannot know whether the toolchain can run an oracle until
    `ensure_node_deps` has installed the packages, which happens inside the
    test. The runner raises `NodeOracleUnavailable` at that point; letting it
    through reports a missing toolchain as a test ERROR, which is exactly the
    misdiagnosis this issue is about. Translated here rather than at each of
    the ~24 call sites, so a new call site cannot forget it.
    """
    # Imported lazily: `evals` is not on the path when conftest is loaded,
    # only once a test that uses it has been collected.
    from evals.oracles import NodeOracleUnavailable

    outcome = yield
    excinfo = getattr(outcome, "excinfo", None)
    if excinfo is not None and isinstance(excinfo[1], NodeOracleUnavailable):
        pytest.skip(str(excinfo[1]))


def assert_fixture_covers(covered: set[str], required: set[str], *, what: str) -> None:
    """Fail unless a fixture supplies every input the predicate under test reads.

    The defect this exists for (#1859): a test asserting that a filter
    returned NOTHING passes vacuously when the fixture contains none of the
    values that filter inspects. Measured on `REAL_ROLLUP_ALL_CONCLUDED`,
    which held two checks that were not members of `AGGREGATED_JOBS` -- so
    "the aggregate is absent although every dependency concluded" was reached
    because the rollup held no dependency at all. Flipping every conclusion
    to unfinished left all 105 tests green.

    An empty result and an empty INPUT read identically from the assertion's
    side, and only one of them is evidence. This makes the fixture's adequacy
    a checked precondition rather than a property nobody states.

    Deliberately narrow. It cannot detect the sibling case where the fixture
    is well-formed but every row is pinned at the one value that drives the
    branch -- there the inputs are present and only varying them shows the
    problem. That half stays a review convention (assert the verdict
    CHANGES), because no assertion inside one test can observe what another
    test failed to vary.

    Args:
        covered: the required values the fixture actually supplies.
        required: every value the predicate under test reads.
        what: named in the failure, e.g. "the all-concluded rollup".
    """
    missing = required - covered
    # Two diagnoses, because they are different bugs. A fixture supplying
    # NONE of the inputs makes the empty result vacuous outright; one
    # supplying some makes it merely unreliable -- the filter may be
    # examining the present values correctly and simply never seeing the
    # absent ones. Saying "none" for the partial case is a false diagnosis
    # that sends the reader looking for the wrong thing (#1862 review).
    reason = (
        "the fixture supplies none of its inputs"
        if not covered & required
        else "the fixture does not supply all of them"
    )
    assert not missing, (
        f"{what} does not cover {sorted(missing)}, so an assertion that the "
        f"filter returned nothing proves little: {reason} (#1859). Add the "
        "missing values, or the test passes whatever the code does."
    )


@pytest.fixture
def mgclient_in_this_process(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the Memgraph probes in this process, where a patched mgclient is.

    On Windows each probe runs mgclient in a child process (issue #2356),
    which a patch of `mgclient.connect` made here never reaches. Everywhere
    else the probes already run here, so this changes nothing there.
    """
    from codebase_rag.stack import health

    monkeypatch.setattr(health, "_mgclient_own_c_runtime", lambda: None)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def go_previewed(monkeypatch: pytest.MonkeyPatch) -> None:
    from codebase_rag import index_engine

    monkeypatch.setattr(
        index_engine, "PREVIEW", frozenset({rag_cs.SupportedLanguage.GO})
    )


@pytest.fixture
def temp_project_root(tmp_path: Path) -> Path:
    return tmp_path


@pytest.fixture(scope="module")
def parsers_and_queries() -> tuple[dict, dict]:
    return load_parsers()


@pytest.fixture
def mock_memgraph_connect() -> Generator[MagicMock, None, None]:
    from unittest.mock import patch

    with patch("codebase_rag.cli.connect_memgraph") as mock_connect:
        mock_ingestor = MagicMock()
        mock_connect.return_value.__enter__ = MagicMock(return_value=mock_ingestor)
        mock_connect.return_value.__exit__ = MagicMock(return_value=False)
        yield mock_connect
