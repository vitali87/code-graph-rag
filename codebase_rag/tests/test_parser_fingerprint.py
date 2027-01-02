# Parser-fingerprint safeguard tests (issues #1977, #1630, #1634, #1720, #3725).
from __future__ import annotations

import ast
import inspect
import json
import textwrap
from collections.abc import Iterator
from importlib import metadata
from pathlib import Path
from typing import IO
from unittest.mock import MagicMock, call, patch

import pytest
from loguru import logger

from codebase_rag import config, engine_frame, index_engine
from codebase_rag import constants as cs
from codebase_rag import logs as ls
from codebase_rag import parser_fingerprint as pf
from codebase_rag.capture import CaptureSelection, resolve_capture
from codebase_rag.checkout_state import state_file
from codebase_rag.cli import _delete_hash_cache
from codebase_rag.graph_updater import (
    GraphUpdater,
    _load_hash_cache,
    _save_parser_fingerprint,
)
from codebase_rag.index_engine import parse_index_engine, resolve_index_engines
from codebase_rag.parser_fingerprint import compute_parser_fingerprint
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.cpp_frontend import frontend as cpp_fe
from codebase_rag.parsers.csharp_frontend import frontend as csharp_fe
from codebase_rag.parsers.go_frontend import frontend as go_fe
from codebase_rag.tests.conftest import is_module_delete, module_delete_paths
from codebase_rag.types_defs import IndexEngineSelection, PropertyDict
from codebase_rag.utils.path_utils import base_module_qn
from evals.cgr_graph import _StatefulIngestor

STALE_FINGERPRINT = "0" * 32


@pytest.fixture
def py_project(temp_repo: Path) -> Path:
    (temp_repo / "module_a.py").write_text("def func_a():\n    pass\n")
    return temp_repo


@pytest.fixture
def warnings_sink() -> Iterator[list[str]]:
    messages: list[str] = []
    handler_id = logger.add(
        lambda m: messages.append(str(m)), level="WARNING", format="{message}"
    )
    yield messages
    logger.remove(handler_id)


@pytest.fixture
def java_on_rust(monkeypatch: pytest.MonkeyPatch) -> None:
    # A build that lists Java too, as Go's Python code is gone and it has one
    # engine to run on.
    monkeypatch.setattr(
        index_engine,
        "rust_engine_languages",
        lambda: frozenset({cs.SupportedLanguage.GO, cs.SupportedLanguage.JAVA}),
    )


def _make_updater(
    repo: Path,
    ingestor: object,
    capture: CaptureSelection | None = None,
    engine: IndexEngineSelection | None = None,
) -> GraphUpdater:
    parsers, queries = load_parsers()
    return GraphUpdater(
        ingestor=ingestor,  # type: ignore[arg-type]
        repo_path=repo,
        parsers=parsers,
        queries=queries,
        capture=capture,
        index_engine=engine,
    )


def _fingerprint_path(repo: Path) -> Path:
    return state_file(repo, cs.PARSER_FINGERPRINT_FILENAME)


def _engines(spec: str) -> dict[cs.SupportedLanguage, cs.IndexEngine]:
    return resolve_index_engines(parse_index_engine(spec))


def test_fingerprint_determinism_source_inputs_and_module_qn_guard(
    tmp_path: Path,
) -> None:
    first = compute_parser_fingerprint()
    assert first == compute_parser_fingerprint()
    assert len(first) == 32
    int(first, 16)

    # Edits to parser dir, extracted modules, path_utils, and Roslyn tool all change digest.
    pkg = tmp_path / "pkg"
    inputs = [
        pkg / cs.PARSER_FINGERPRINT_SOURCE_DIRS[0] / "some_parser.py",
        pkg / "function_registry.py",
        pkg / "ast_cache.py",
        pkg / "utils" / "path_utils.py",
        pkg / cs.PARSER_FINGERPRINT_TOOL_DIR / "Frontend.cs",
    ]
    assert {"function_registry.py", "ast_cache.py", "utils/path_utils.py"} <= set(
        cs.PARSER_FINGERPRINT_SOURCE_FILES
    )
    for src in inputs:
        src.parent.mkdir(parents=True, exist_ok=True)
        src.write_text("A = 1\n")
        before = compute_parser_fingerprint(pkg)
        assert compute_parser_fingerprint(pkg) == before
        src.write_text("A = 2\n")
        assert compute_parser_fingerprint(pkg) != before, src

    # Structural forcing function: every package-internal object referenced by `base_module_qn`
    # must live inside a fingerprinted source file or directory.
    package_root = Path(cs.__file__).resolve().parent.parent

    def _rel(obj: object) -> str | None:
        try:
            source = inspect.getsourcefile(obj)  # type: ignore[arg-type]
        except TypeError:
            return None
        if not source:
            return None
        path = Path(source).resolve()
        return (
            path.relative_to(package_root).as_posix()
            if path.is_relative_to(package_root)
            else None
        )

    def _covered(rel: str) -> bool:
        return rel in cs.PARSER_FINGERPRINT_SOURCE_FILES or rel.startswith(
            tuple(f"{d}/" for d in cs.PARSER_FINGERPRINT_SOURCE_DIRS)
        )

    defining_module = inspect.getmodule(base_module_qn)
    assert defining_module is not None
    tree = ast.parse(textwrap.dedent(inspect.getsource(base_module_qn)))
    referenced = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    subjects = {base_module_qn} | {
        obj
        for name in referenced
        if (obj := getattr(defining_module, name, None)) is not None
    }
    uncovered = sorted(
        rel for obj in subjects if (rel := _rel(obj)) and not _covered(rel)
    )
    assert not uncovered, uncovered


def test_frontend_modes_availability_and_compile_db_streaming(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # C# AUTO/HYBRID/TREESITTER resolve to effective mode.
    monkeypatch.setattr(config.settings, "CSHARP_FRONTEND", cs.CSharpFrontend.AUTO)
    monkeypatch.setattr(csharp_fe, "csharp_frontend_available", lambda: True)
    fp_cs_hybrid = compute_parser_fingerprint()
    monkeypatch.setattr(csharp_fe, "csharp_frontend_available", lambda: False)
    fp_cs_ts = compute_parser_fingerprint()
    assert fp_cs_hybrid != fp_cs_ts

    monkeypatch.setattr(config.settings, "CSHARP_FRONTEND", cs.CSharpFrontend.HYBRID)
    monkeypatch.setattr(csharp_fe, "csharp_frontend_available", lambda: True)
    assert compute_parser_fingerprint() == fp_cs_hybrid
    monkeypatch.setattr(csharp_fe, "csharp_frontend_available", lambda: False)
    assert compute_parser_fingerprint() == fp_cs_ts
    monkeypatch.setattr(
        config.settings, "CSHARP_FRONTEND", cs.CSharpFrontend.TREESITTER
    )
    assert compute_parser_fingerprint() == fp_cs_ts

    # C++ frontend setting, libclang availability, and compile_commands.json sensitivity.
    monkeypatch.setattr(cpp_fe, "cpp_frontend_available", lambda: True)
    monkeypatch.setattr(config.settings, "CPP_FRONTEND", cs.CppFrontend.TREESITTER)
    fp_cpp_ts = compute_parser_fingerprint()
    monkeypatch.setattr(config.settings, "CPP_FRONTEND", cs.CppFrontend.HYBRID)
    assert compute_parser_fingerprint() != fp_cpp_ts

    repo = tmp_path / "repo"
    repo.mkdir()
    db = repo / "compile_commands.json"
    before_db = compute_parser_fingerprint(repo_path=repo)
    db.write_text('[{"arguments": ["c++", "-O0"]}]', encoding="utf-8")
    with_db = compute_parser_fingerprint(repo_path=repo)
    assert with_db != before_db
    db.write_text('[{"arguments": ["c++", "-DFEATURE"]}]', encoding="utf-8")
    assert compute_parser_fingerprint(repo_path=repo) != with_db

    # Degraded mode ignores compile_commands.json.
    monkeypatch.setattr(cpp_fe, "cpp_frontend_available", lambda: False)
    repo2 = tmp_path / "repo2"
    repo2.mkdir()
    before_deg = compute_parser_fingerprint(repo_path=repo2)
    (repo2 / "compile_commands.json").write_text("[]", encoding="utf-8")
    assert compute_parser_fingerprint(repo_path=repo2) == before_deg

    # Compilation database is streamed in bounded chunks.
    monkeypatch.setattr(cpp_fe, "cpp_frontend_available", lambda: True)
    db.write_bytes(b"x" * (pf._FILE_HASH_CHUNK_SIZE * 2 + 17))
    read_sizes: list[int] = []
    original_open = Path.open

    class _Rec:
        def __init__(self, stream: IO[bytes]) -> None:
            self._s = stream

        def read(self, size: int = -1) -> bytes:
            read_sizes.append(size)
            return self._s.read(size)

        def __enter__(self) -> _Rec:
            return self

        def __exit__(self, *_exc: object) -> None:
            self._s.close()

    monkeypatch.setattr(
        Path, "open", lambda self, mode="rb": _Rec(original_open(self, "rb"))
    )
    entries = pf._repo_frontend_inputs(repo)
    assert any(e.startswith("CPP_COMPDB=") for e in entries)
    assert read_sizes
    assert all(0 < s <= pf._FILE_HASH_CHUNK_SIZE for s in read_sizes)


@pytest.mark.usefixtures("no_engine_preview")
def test_capture_engine_and_rust_extension_are_parser_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Capture env, explicit selection, deduplication, and function-local toggle.
    monkeypatch.setattr(config.settings, "CGR_CAPTURE", "")
    base = compute_parser_fingerprint()
    monkeypatch.setattr(config.settings, "CGR_CAPTURE", "io")
    assert compute_parser_fingerprint() != base
    assert compute_parser_fingerprint(
        capture=resolve_capture([])
    ) != compute_parser_fingerprint(capture=resolve_capture(["io"]))
    assert compute_parser_fingerprint(
        capture=resolve_capture(["io"])
    ) == compute_parser_fingerprint(capture=resolve_capture(["io", "io"]))
    monkeypatch.setattr(config.settings, "CAPTURE_FUNCTION_LOCAL_DEFINITIONS", True)
    t_fp = compute_parser_fingerprint()
    monkeypatch.setattr(config.settings, "CAPTURE_FUNCTION_LOCAL_DEFINITIONS", False)
    assert compute_parser_fingerprint() != t_fp

    # Equivalent resolved index engines share a fingerprint: Go and the
    # JavaScript family have no other engine, so only a selection that moves
    # another language, Python or here Java under a preview, has one of its
    # own.
    fps = set()
    for spec in (
        "auto",
        "python",
        "rust,python=python",
        "go=rust",
        "auto,go=python",
        "python,java=rust",
        "javascript=python,typescript=python,tsx=python",
        "javascript=rust,typescript=rust,tsx=rust",
    ):
        monkeypatch.setattr(config.settings, "INDEX_ENGINE", spec)
        fps.add(compute_parser_fingerprint())
        fps.add(compute_parser_fingerprint(engines=_engines(spec)))
    assert len(fps) == 1
    on_rust = {
        compute_parser_fingerprint(engines=_engines(spec))
        for spec in ("rust", "python=rust")
    }
    assert len(on_rust) == 1
    assert not on_rust & fps
    with monkeypatch.context() as previewed:
        previewed.setattr(
            index_engine, "PREVIEW", frozenset({cs.SupportedLanguage.JAVA})
        )
        assert compute_parser_fingerprint(engines=_engines("java=rust")) not in fps
        assert compute_parser_fingerprint(engines=_engines("java=python")) in fps
    monkeypatch.setattr(config.settings, "INDEX_ENGINE", "auto")

    # Rust extension version is an input and changes the fingerprint.
    installed_ver = metadata.version(cs.RUST_EXTENSION_DIST)
    assert (
        cs.GRAMMAR_VERSION_FMT.format(
            name=cs.RUST_EXTENSION_DIST, version=installed_ver
        )
        in pf._grammar_versions()
    )

    class _Dist:
        def __init__(self, name: str, version: str) -> None:
            self.name = name
            self.version = version

    def _set_dists(ver: str) -> None:
        dists = [
            _Dist(f"{cs.GRAMMAR_DIST_PREFIX}-python", "0.23.0"),
            _Dist(cs.RUST_EXTENSION_DIST, ver),
        ]
        monkeypatch.setattr(pf.metadata, "distributions", lambda: iter(dists))

    _set_dists("0.1.8")
    v1 = compute_parser_fingerprint()
    _set_dists("0.1.9")
    assert compute_parser_fingerprint() != v1
    _set_dists("0.1.8")
    assert compute_parser_fingerprint() == v1


def test_index_engine_identity_and_switch_reparses_once(
    py_project: Path,
    mock_ingestor: MagicMock,
    warnings_sink: list[str],
    monkeypatch: pytest.MonkeyPatch,
    java_on_rust: None,
) -> None:
    # Different resolved engine changes digest; mapping order does not; setting fallback matches explicit.
    on_rust = compute_parser_fingerprint(engines=_engines("java=rust"))
    assert on_rust != compute_parser_fingerprint(engines=_engines("python"))
    eng = _engines("java=rust")
    assert on_rust == compute_parser_fingerprint(
        engines=dict(reversed(list(eng.items())))
    )
    monkeypatch.setattr(config.settings, "INDEX_ENGINE", "python")
    fp_py = compute_parser_fingerprint()
    monkeypatch.setattr(config.settings, "INDEX_ENGINE", "java=rust")
    assert compute_parser_fingerprint() == on_rust
    assert on_rust != fp_py

    # Switching engines on an indexed project reparses once, warns, then settles.
    (py_project / "module_b.py").write_text("def func_b():\n    pass\n")
    _make_updater(py_project, mock_ingestor, engine=parse_index_engine("python")).run()
    moved = _make_updater(
        py_project, mock_ingestor, engine=parse_index_engine("java=rust")
    )
    moved.run()
    assert moved._reparsed_file_keys == {"module_a.py", "module_b.py"}
    assert any(ls.PARSER_FINGERPRINT_MISMATCH in m for m in warnings_sink)
    settled = _make_updater(
        py_project, mock_ingestor, engine=parse_index_engine("java=rust")
    )
    settled.run()
    assert settled._reparsed_file_keys == set()


def test_stamping_death_before_flush_fast_path_io_and_clean(
    py_project: Path, mock_ingestor: MagicMock, warnings_sink: list[str], tmp_path: Path
) -> None:
    # Death before final flush leaves no stamp; successful run writes stamp, is not indexed, keeps fast path.
    u_fail = _make_updater(py_project, mock_ingestor)
    with (
        patch.object(u_fail, "_prune_orphan_nodes", side_effect=RuntimeError("boom")),
        pytest.raises(RuntimeError, match="boom"),
    ):
        u_fail.run()
    assert not _fingerprint_path(py_project).exists()

    _make_updater(py_project, mock_ingestor).run()
    stamp = _fingerprint_path(py_project)
    assert stamp.read_text(encoding="utf-8").strip() == compute_parser_fingerprint(
        repo_path=py_project
    )
    assert _make_updater(py_project, mock_ingestor)._is_already_in_sync() is True
    assert cs.PARSER_FINGERPRINT_FILENAME not in _load_hash_cache(
        state_file(py_project, cs.HASH_CACHE_FILENAME)
    )

    # Forced rebuild refreshes stale stamp.
    stamp.write_text(STALE_FINGERPRINT, encoding="utf-8")
    _make_updater(py_project, mock_ingestor).run(force=True)
    assert stamp.read_text(encoding="utf-8").strip() == compute_parser_fingerprint(
        repo_path=py_project
    )

    # Unwritable stamp warns without raising; _delete_hash_cache removes all state files.
    stamp_dir = state_file(tmp_path / "io", cs.PARSER_FINGERPRINT_FILENAME)
    stamp_dir.mkdir(parents=True)
    _save_parser_fingerprint(stamp_dir, STALE_FINGERPRINT)
    assert any(str(stamp_dir) in m for m in warnings_sink)

    clean_dir = tmp_path / "clean"
    clean_dir.mkdir()
    for name in (
        cs.HASH_CACHE_FILENAME,
        cs.DIR_MTIMES_FILENAME,
        cs.PARSER_FINGERPRINT_FILENAME,
    ):
        (clean_dir / name).write_text(cs.JSON_EMPTY_OBJECT, encoding="utf-8")
    _delete_hash_cache(clean_dir)
    for name in (
        cs.HASH_CACHE_FILENAME,
        cs.DIR_MTIMES_FILENAME,
        cs.PARSER_FINGERPRINT_FILENAME,
    ):
        assert not state_file(clean_dir, name).exists()


def test_stale_stamp_reparses_reindexes_and_drops_deleted_files(
    py_project: Path,
) -> None:
    store = _StatefulIngestor()
    (py_project / "module_b.py").write_text("def func_b():\n    pass\n")
    updater = _make_updater(py_project, store)
    updater.run()

    # Matching stamp only reparses newly added files.
    (py_project / "module_c.py").write_text("def func_c():\n    pass\n")
    u_match = _make_updater(py_project, store)
    u_match.run()
    assert u_match._reparsed_file_keys == {"module_c.py"}

    # Stale stamp re-indexes without @N duplicates, drops deleted module_b before reparsing, and settles.
    (py_project / "module_b.py").unlink()
    _fingerprint_path(py_project).write_text(STALE_FINGERPRINT, encoding="utf-8")
    events: list[tuple[str, str]] = []
    real_write, real_node = store.execute_write, store.ensure_node_batch

    def spy_write(query: str, params: PropertyDict | None = None) -> None:
        path = str((params or {}).get(cs.KEY_PATH, ""))
        if is_module_delete(query):
            events.extend(
                ("delete_module", deleted)
                for deleted in module_delete_paths([call(query, params)])
            )
        elif query == cs.CYPHER_DELETE_FILE:
            events.append(("delete_file", path))
        real_write(query, params)

    def spy_node(label: str, properties: PropertyDict) -> None:
        events.append(("node", str(properties.get(cs.KEY_QUALIFIED_NAME, ""))))
        real_node(label, properties)

    store.execute_write = spy_write  # type: ignore[method-assign]
    store.ensure_node_batch = spy_node  # type: ignore[method-assign]

    updater.run()
    assert updater._is_full_build is False
    assert updater._reparsed_file_keys == {"module_a.py", "module_c.py"}
    mod_a = base_module_qn(Path("module_a.py"), py_project.name)
    mod_b = base_module_qn(Path("module_b.py"), py_project.name)
    assert (cs.NodeLabel.MODULE.value, mod_b) not in store.nodes
    assert updater.factory.function_registry.variants(f"{mod_a}.func_a") == [
        f"{mod_a}.func_a"
    ]
    assert events.index(("delete_module", "module_b.py")) < events.index(
        ("node", mod_a)
    )
    assert any(k == "delete_file" and p.endswith("module_b.py") for k, p in events)

    settled = _make_updater(py_project, store)
    assert settled._is_already_in_sync() is True
    settled.run()
    assert settled._reparsed_file_keys == set()


def test_stale_stamp_marked_vs_unmarked_unreadable_file(
    py_project: Path, mock_ingestor: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    (py_project / "module_b.py").write_text("def func_b():\n    pass\n")
    _make_updater(py_project, mock_ingestor).run()
    real_changes = engine_frame.frame_changes

    def _refuse(*, mark: bool):
        def _wrapper(baseline, inputs, single, graph_paths):
            found = real_changes(baseline, inputs, single, graph_paths)
            assert found is not None
            hashes = (
                tuple(
                    (k, cs.HASH_CACHE_UNREADABLE if k == "module_b.py" else v)
                    for k, v in found.hashes
                )
                if mark
                else tuple((k, v) for k, v in found.hashes if k != "module_b.py")
            )
            return found._replace(
                hashes=hashes,
                unreadable=tuple(sorted({*found.unreadable, "module_b.py"})),
                current=found.current - {"module_b.py"},
                changed=tuple((k, n) for k, n in found.changed if k != "module_b.py"),
            )

        return _wrapper

    # Unmarked unreadable file holds the stale stamp back.
    _fingerprint_path(py_project).write_text(STALE_FINGERPRINT, encoding="utf-8")
    monkeypatch.setattr(engine_frame, "frame_changes", _refuse(mark=False))
    _make_updater(py_project, mock_ingestor).run()
    assert (
        _fingerprint_path(py_project).read_text(encoding="utf-8").strip()
        == STALE_FINGERPRINT
    )

    # Marked unreadable file lets stamp through, and next run retries module_b alone.
    monkeypatch.setattr(engine_frame, "frame_changes", _refuse(mark=True))
    _make_updater(py_project, mock_ingestor).run()
    assert _fingerprint_path(py_project).read_text(
        encoding="utf-8"
    ).strip() == compute_parser_fingerprint(repo_path=py_project)
    monkeypatch.setattr(engine_frame, "frame_changes", real_changes)
    retry = _make_updater(py_project, mock_ingestor)
    assert retry._is_already_in_sync() is False
    retry.run()
    assert retry._reparsed_file_keys == {"module_b.py"}


def test_stale_stamp_with_corrupt_or_partial_cache(py_project: Path) -> None:
    store = _StatefulIngestor()
    (py_project / "module_b.py").write_text("def func_b():\n    pass\n")
    updater = _make_updater(py_project, store)
    updater.run()

    # Cache omitting an already-indexed file still asks graph & avoids duplicates.
    cache_path = state_file(py_project, cs.HASH_CACHE_FILENAME)
    cache = json.loads(cache_path.read_text(encoding="utf-8"))
    del cache["module_b.py"]
    cache_path.write_text(json.dumps(cache), encoding="utf-8")
    _fingerprint_path(py_project).write_text(STALE_FINGERPRINT, encoding="utf-8")
    updater.run()
    assert updater._is_full_build is False
    qn_b = f"{base_module_qn(Path('module_b.py'), py_project.name)}.func_b"
    assert updater.factory.function_registry.variants(qn_b) == [qn_b]

    # Corrupt JSON cache falls back to full build without duplicating nodes.
    cache_path.write_text('{"module_a.py": "ab')
    _fingerprint_path(py_project).write_text(STALE_FINGERPRINT, encoding="utf-8")
    updater.run()
    assert updater._is_full_build is True
    qn_a = f"{base_module_qn(Path('module_a.py'), py_project.name)}.func_a"
    assert updater.factory.function_registry.variants(qn_a) == [qn_a]


@pytest.mark.usefixtures("no_engine_preview")
def test_staleness_warnings_and_equivalent_engine_selections(
    py_project: Path, mock_ingestor: MagicMock, warnings_sink: list[str]
) -> None:
    # Fresh and matching syncs stay quiet; equivalent engine selections reparse nothing.
    # Go is on Rust under all of them, and nothing else is.
    _make_updater(py_project, mock_ingestor, engine=parse_index_engine("python")).run()
    for spec in ("python,java=rust", "python,go=python", "python,go=rust"):
        u = _make_updater(py_project, mock_ingestor, engine=parse_index_engine(spec))
        u.run()
        assert u._reparsed_file_keys == set(), spec
    assert not any(ls.PARSER_FINGERPRINT_MISMATCH in m for m in warnings_sink)

    # Stale stamp warns even on in-sync fast path.
    _fingerprint_path(py_project).write_text(STALE_FINGERPRINT, encoding="utf-8")
    u_stale = _make_updater(py_project, mock_ingestor)
    assert u_stale._is_already_in_sync() is True
    u_stale.run()
    assert any(ls.PARSER_FINGERPRINT_MISMATCH in m for m in warnings_sink)

    # Missing stamp with existing cache warns.
    warnings_sink.clear()
    _fingerprint_path(py_project).unlink()
    _make_updater(py_project, mock_ingestor).run()
    assert any(ls.PARSER_FINGERPRINT_MISMATCH in m for m in warnings_sink)

    # Enabling capture warns once, repeating same capture stays quiet.
    warnings_sink.clear()
    _make_updater(py_project, mock_ingestor, resolve_capture(["io"])).run()
    assert any(ls.PARSER_FINGERPRINT_MISMATCH in m for m in warnings_sink)
    warnings_sink.clear()
    _make_updater(py_project, mock_ingestor, resolve_capture(["io"])).run()
    assert not any(ls.PARSER_FINGERPRINT_MISMATCH in m for m in warnings_sink)


def test_go_analysis_toolchain_changes_only_active_fingerprints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(go_fe, "go_frontend_available", lambda: True)
    monkeypatch.setattr(config.settings, "GO_FRONTEND", cs.GoFrontend.GOTYPES)
    monkeypatch.setenv("GOENV", str(tmp_path / "goenv"))
    monkeypatch.delenv("GOTOOLCHAIN", raising=False)
    (tmp_path / "goenv").write_bytes(b"GOTOOLCHAIN=local\n")
    (tmp_path / "go.mod").write_text("module example.com/m\n\ngo 1.22\n")
    local = compute_parser_fingerprint(repo_path=tmp_path)
    monkeypatch.setenv("GOTOOLCHAIN", "local")
    assert compute_parser_fingerprint(repo_path=tmp_path) == local
    monkeypatch.setenv("GOTOOLCHAIN", "auto")
    assert compute_parser_fingerprint(repo_path=tmp_path) != local
    monkeypatch.setattr(config.settings, "GO_FRONTEND", cs.GoFrontend.TREESITTER)
    inactive = compute_parser_fingerprint(repo_path=tmp_path)
    monkeypatch.setenv("GOTOOLCHAIN", "path")
    assert compute_parser_fingerprint(repo_path=tmp_path) == inactive


def test_a_toolchain_a_module_or_its_workspace_asks_for_is_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(go_fe, "go_frontend_available", lambda: True)
    monkeypatch.setattr(config.settings, "GO_FRONTEND", cs.GoFrontend.GOTYPES)
    monkeypatch.setattr(
        pf,
        "_probe_version",
        lambda *_args: "go version go1.24.3 linux/amd64",
    )
    monkeypatch.setenv("GOENV", "off")
    monkeypatch.delenv("GOWORK", raising=False)
    monkeypatch.setenv("GOTOOLCHAIN", "auto")
    repo = tmp_path / "repo"
    module = repo / "sub" / "go.mod"
    module.parent.mkdir(parents=True)

    def stamp(manifest: Path, lines: str) -> str:
        manifest.write_text(f"{lines}\n")
        return compute_parser_fingerprint(repo_path=repo)

    head = "module example.com/m\n\ngo 1.22"
    base = stamp(module, head)
    # The installed Go runs what an older version asks for.
    assert stamp(module, f"{head}\ntoolchain go1.24.3") == base
    newer = stamp(module, f"{head}\ntoolchain go1.25.1")
    assert newer != base
    assert stamp(module, f"{head}\ntoolchain go1.25.2") != newer
    assert stamp(module, "module example.com/m\n\ngo 1.25.1 // now") == newer
    monkeypatch.setenv("GOTOOLCHAIN", "local")
    local = compute_parser_fingerprint(repo_path=repo)
    assert stamp(module, head) == local

    # A workspace above the repository chooses for the modules in it.
    monkeypatch.setenv("GOTOOLCHAIN", "auto")
    workspace = tmp_path / "go.work"
    assert stamp(workspace, "go 1.22\n\nuse ./repo/sub") == base
    assert stamp(workspace, "go 1.22\ntoolchain go1.25.1") == newer
    monkeypatch.setenv("GOWORK", "off")
    assert compute_parser_fingerprint(repo_path=repo) == base
    monkeypatch.setenv("GOWORK", str(workspace))
    assert compute_parser_fingerprint(repo_path=repo) == newer
