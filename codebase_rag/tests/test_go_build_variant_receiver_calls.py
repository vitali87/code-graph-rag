"""Each build's copy of a Go receiver method keeps its own body (#3951).

`m_linux.go` and `m_windows.go` each declare `func (T) M()` on the one `T`
of `t.go`, so the second copy registers as `T.M@3`. Go receiver methods
register after every file is parsed, and recorded where they landed only at
the method's name, while the call pass finds a body's method at the start
of its declaration. That missed, the pass rebuilt the plain `T.M` from the
receiver, and the second body's calls, and the reads the I/O walk finds in
it, went out of the first method. A type declared inside a body took its
parent from the same rebuilt name: the first method, or its file when the
receiver type sat in a file parsed later.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.capture import CaptureSelection, resolve_capture
from codebase_rag.checkout_state import state_file
from codebase_rag.config import settings
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.tests.test_incremental_interface_skip import _diff, _snapshot
from evals.cgr_graph import _StatefulIngestor

# The runs on the real go/types helper share its build, and the fingerprint's
# tool and grammar versions are read once (conftest).
pytestmark = pytest.mark.usefixtures(
    "one_go_helper_per_session", "fingerprint_inputs_once_per_session"
)

_PROJECT = "proj"
_GO_MOD = "module example.com/proj\n\ngo 1.22\n"
_TYPES = "package p\n\ntype T struct{}\n\nfunc a() {}\n\nfunc b() {}\n"
_LINUX = "package p\n\nfunc (T) M() { a() }\n"
_WINDOWS = "package p\n\nfunc (T) M() { b() }\n"

# Natural qn for the copy parsed first, the line-suffixed one for the other.
_M = f"{_PROJECT}.p.t.T.M"
_M_WINDOWS = f"{_PROJECT}.p.t.T.M@3"
_A = f"{_PROJECT}.p.t.a"
_B = f"{_PROJECT}.p.t.b"


def _write(root: Path, files: dict[str, str]) -> Path:
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding=cs.ENCODING_UTF8)
    return root


def _layout(root: Path) -> Path:
    return _write(
        root,
        {
            "go.mod": _GO_MOD,
            "p/t.go": _TYPES,
            "p/m_linux.go": _LINUX,
            "p/m_windows.go": _WINDOWS,
        },
    )


def _set_frontend(
    root: Path, monkeypatch: pytest.MonkeyPatch, frontend: cs.GoFrontend
) -> None:
    monkeypatch.setattr(settings, "GO_FRONTEND", frontend)
    if frontend != cs.GoFrontend.GOTYPES:
        return
    from codebase_rag.parsers.go_frontend import (
        go_frontend_available,
        run_go_frontend,
    )

    if shutil.which("go") is None or not go_frontend_available():
        pytest.skip("go toolchain not available")
    if not run_go_frontend(root).call_sites:
        pytest.skip("gotypes frontend could not build in this environment")


def _updater(
    store: _StatefulIngestor | MagicMock,
    root: Path,
    capture: CaptureSelection | None = None,
) -> GraphUpdater:
    parsers, queries = load_parsers()
    if cs.SupportedLanguage.GO not in parsers:
        pytest.skip("go parser not available")
    return GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name=_PROJECT,
        skip_embeddings=True,
        capture=capture,
    )


def _index(root: Path) -> _StatefulIngestor:
    store = _StatefulIngestor()
    _updater(store, root).run(force=True)
    store.flush_all()
    return store


def _edges(store: _StatefulIngestor, rel: cs.RelationshipType) -> set[tuple[str, str]]:
    return {
        (str(edge[1]), str(edge[4])) for edge in store.keyed_edges if edge[2] == rel
    }


def _method_calls(store: _StatefulIngestor) -> set[tuple[str, str]]:
    return {
        (caller, callee)
        for caller, callee in _edges(store, cs.RelationshipType.CALLS)
        if caller in (_M, _M_WINDOWS)
    }


def _touch_after_last_sync(root: Path, path: Path) -> None:
    # The hash cache's mtime is the last sync; an mtime after it makes the
    # next incremental run read the file again.
    cache_mtime = state_file(root, cs.HASH_CACHE_FILENAME).stat().st_mtime
    os.utime(path, (cache_mtime + 1, cache_mtime + 1))


@pytest.mark.parametrize("frontend", [cs.GoFrontend.TREESITTER, cs.GoFrontend.GOTYPES])
def test_each_copy_calls_out_of_its_own_body(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch, frontend: cs.GoFrontend
) -> None:
    # The issue's tree. go/types answers each callee; the caller is the
    # definition pass's record either way.
    root = _layout(temp_repo / _PROJECT)
    _set_frontend(root, monkeypatch, frontend)
    store = _index(root)
    assert _edges(store, cs.RelationshipType.DEFINES_METHOD) >= {
        (f"{_PROJECT}.p.t.T", _M),
        (f"{_PROJECT}.p.t.T", _M_WINDOWS),
    }
    assert _method_calls(store) == {(_M, _A), (_M_WINDOWS, _B)}


@pytest.mark.parametrize(
    "types_file",
    [
        # Parsed after both methods: the receiver did not resolve yet when the
        # body's type was placed, so it fell back to the method's file.
        "t.go",
        # Parsed before them: the rebuilt name was the first copy's.
        "a.go",
    ],
)
def test_a_type_declared_in_each_copy_belongs_to_that_copy(
    temp_repo: Path, types_file: str
) -> None:
    root = _write(
        temp_repo / _PROJECT,
        {
            "go.mod": _GO_MOD,
            f"p/{types_file}": _TYPES,
            "p/m_linux.go": "package p\n\nfunc (T) M() {\n\ttype la struct{}\n}\n",
            "p/m_windows.go": "package p\n\nfunc (T) M() {\n\ttype lb struct{}\n}\n",
        },
    )
    store = _index(root)
    owner = f"{_PROJECT}.p.{Path(types_file).stem}.T"
    local_types = {
        (parent, child)
        for parent, child in _edges(store, cs.RelationshipType.DEFINES)
        if child.rsplit(cs.SEPARATOR_DOT, 1)[-1] in ("la", "lb")
    }
    assert local_types == {
        (f"{owner}.M", f"{_PROJECT}.p.m_linux.la"),
        (f"{owner}.M@3", f"{_PROJECT}.p.m_windows.lb"),
    }


def test_each_copy_reads_from_its_own_body(temp_repo: Path) -> None:
    # The I/O walk is handed its caller by the call pass, so each read went
    # out of the method the body's calls did.
    root = _write(
        temp_repo / _PROJECT,
        {
            "go.mod": _GO_MOD,
            "p/t.go": "package p\n\ntype T struct{}\n",
            "p/m_linux.go": (
                'package p\n\nimport "os"\n\nfunc (T) M() { os.Getenv("LINUX") }\n'
            ),
            "p/m_windows.go": (
                'package p\n\nimport "os"\n\nfunc (T) M() { os.Getenv("WINDOWS") }\n'
            ),
        },
    )
    ingestor = MagicMock()
    _updater(ingestor, root, resolve_capture([cs.CaptureGroup.IO])).run(force=True)
    reads = {
        (str(c.args[0][2]), str(c.args[2][2]))
        for c in ingestor.ensure_relationship_batch.call_args_list
        if c.args[1] == cs.RelationshipType.READS_FROM
    }
    assert reads == {
        (_M, "resource::ENV::LINUX"),
        (f"{_M}@5", "resource::ENV::WINDOWS"),
    }


def test_an_incremental_sync_of_one_copy_matches_a_fresh_index(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The windows copy now calls `a`; the sync re-parses its package and must
    # leave no edge out of either copy that a clean index would not draw.
    monkeypatch.setattr(settings, "GO_FRONTEND", cs.GoFrontend.TREESITTER)
    root = _layout(temp_repo / _PROJECT)
    store = _StatefulIngestor()
    _updater(store, root).run(force=True)
    assert _method_calls(store) == {(_M, _A), (_M_WINDOWS, _B)}

    windows = root / "p" / "m_windows.go"
    windows.write_text(_WINDOWS.replace("b()", "a()"), encoding=cs.ENCODING_UTF8)
    _touch_after_last_sync(root, windows)
    _updater(store, root).run(force=False)
    assert _method_calls(store) == {(_M, _A), (_M_WINDOWS, _A)}

    clean = _StatefulIngestor()
    _updater(clean, root).run(force=True)
    synced, fresh = _snapshot(store), _snapshot(clean)
    assert synced == fresh, _diff(synced, fresh)


def test_a_reused_updater_forgets_both_records_of_a_reparsed_copy(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A copy records its place twice, at its declaration and at its name.
    # Renamed in place, the windows copy keeps both positions, so a record
    # its module did not drop before the re-parse would still name `M@3`.
    monkeypatch.setattr(settings, "GO_FRONTEND", cs.GoFrontend.TREESITTER)
    root = _layout(temp_repo / _PROJECT)
    store = _StatefulIngestor()
    updater = _updater(store, root)
    updater.run(force=True)
    module = f"{_PROJECT}.p.m_windows"
    locations = updater.factory.definition_processor.function_locations
    # Line 3: the declaration starts at column 0 and its name at column 9.
    assert {
        key: location.qualified_name
        for key, location in locations.items()
        if key[0] == module
    } == {(module, 3, 0): _M_WINDOWS, (module, 3, 9): _M_WINDOWS}

    windows = root / "p" / "m_windows.go"
    windows.write_text(_WINDOWS.replace("M()", "N()"), encoding=cs.ENCODING_UTF8)
    _touch_after_last_sync(root, windows)
    updater.run(force=False)
    renamed = f"{_PROJECT}.p.t.T.N"
    assert {
        key: location.qualified_name
        for key, location in locations.items()
        if key[0] == module
    } == {(module, 3, 0): renamed, (module, 3, 9): renamed}
    assert (renamed, _B) in _edges(store, cs.RelationshipType.CALLS)
