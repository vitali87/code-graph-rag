from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from codebase_rag import constants as cs
from codebase_rag import cypher_queries as cq
from codebase_rag.capture import CaptureSelection, resolve_capture
from codebase_rag.cli import app
from codebase_rag.config import settings
from codebase_rag.graph_updater import (
    CaptureChangedError,
    GraphUpdater,
    ReingestAborted,
)
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.frontends.protocol import empty_facts
from codebase_rag.parsers.frontends.registry import FRONTENDS
from codebase_rag.services import QueryingIngestorProtocol
from codebase_rag.sync_lock import SyncInProgressError, repo_sync_lock
from codebase_rag.tests.test_go_engine_index import _embedded_graph


def _updater(
    root: Path, tokens: list[str] | None, override: CaptureSelection | None = None
) -> GraphUpdater:
    store = MagicMock(spec=QueryingIngestorProtocol)
    recorded = None if tokens is None else sorted(resolve_capture(tokens).enabled_rels)
    store.fetch_all.return_value = [
        {
            "root_path": str(root.resolve()),
            "captured_relationships": recorded,
            "python_frontend": "jedi",
        }
    ]
    parsers, queries = load_parsers()
    return GraphUpdater(store, root, parsers, queries, capture=override)


@pytest.mark.parametrize(
    "tokens", [["io"], ["none"], ["none", "structure", "EXPOSES"], ["all", "-CALLS"]]
)
def test_restore_exact_capture(tmp_path: Path, tokens: list[str]) -> None:
    assert _updater(tmp_path, tokens).capture == resolve_capture(tokens)


def test_explicit_capture_and_legacy_projects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    explicit = resolve_capture(["none", "CALLS"])
    assert _updater(tmp_path, ["io"], explicit).capture == explicit
    monkeypatch.setattr(settings, "CGR_CAPTURE", "io")
    assert _updater(tmp_path, None).capture == resolve_capture(["io"])


def test_a_failed_settings_read_cannot_change_a_partial_sync(tmp_path: Path) -> None:
    store = MagicMock(spec=QueryingIngestorProtocol)
    store.fetch_all.side_effect = RuntimeError("settings unavailable")
    parsers, queries = load_parsers()
    source = tmp_path / "app.py"
    source.write_text("pass")
    with pytest.raises(RuntimeError, match="settings unavailable"):
        GraphUpdater(store, source, parsers, queries)

    state = tmp_path / "state"
    state.mkdir()
    (state / cs.HASH_CACHE_FILENAME).write_text("{}")
    with pytest.raises(RuntimeError, match="settings unavailable"):
        GraphUpdater(store, tmp_path, parsers, queries, state_dir=state)

    (tmp_path / cs.HASH_CACHE_FILENAME).write_text("{}")
    with pytest.raises(RuntimeError, match="settings unavailable"):
        GraphUpdater(store, tmp_path, parsers, queries)


def test_recorded_jedi_frontend_runs_with_heuristic_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "PYTHON_FRONTEND", cs.PythonFrontend.HEURISTIC)
    updater = _updater(tmp_path, ["io"])
    path = tmp_path / "caller.py"
    updater._parsed_files.append((path, cs.SupportedLanguage.PYTHON))
    frontend = FRONTENDS[cs.SupportedLanguage.PYTHON]
    with (
        patch.object(frontend, "available", return_value=True),
        patch.object(frontend, "run", return_value=empty_facts()) as run,
    ):
        updater._run_python_frontend()
    run.assert_called_once_with(
        tmp_path, [path], exclude_paths=None, unignore_paths=None
    )


def test_recorded_frontend_is_local_to_the_updater(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "PYTHON_FRONTEND", cs.PythonFrontend.HEURISTIC)
    updater = _updater(tmp_path, ["io"])
    assert updater.python_frontend == cs.PythonFrontend.JEDI
    assert settings.PYTHON_FRONTEND == cs.PythonFrontend.HEURISTIC


@pytest.mark.parametrize(
    "args", [[], ["--capture", "none,structure", "--capture", "io"]]
)
def test_cli_capture_is_an_explicit_override(tmp_path: Path, args: list[str]) -> None:
    with (
        patch("codebase_rag.cli.connect_memgraph") as connection,
        patch("codebase_rag.structural_check.indexed_scope", return_value=(None, None)),
        patch("codebase_rag.structural_check.run_check", return_value={}) as check,
    ):
        connection.return_value.__enter__.return_value.list_projects.return_value = [
            "proj"
        ]
        result = CliRunner().invoke(
            app, ["check", "--repo-path", str(tmp_path), "--project", "proj", *args]
        )
    assert result.exit_code == 0, result.output
    expected = resolve_capture(["none", "structure", "io"]) if args else None
    assert check.call_args.kwargs["capture"] == expected


@pytest.mark.parametrize("filename", ["api.py", "api.pyi"])
def test_frontend_persists_until_last_python_file_is_removed(
    tmp_path: Path, filename: str
) -> None:
    root = tmp_path / "proj"
    root.mkdir()
    api = root / filename
    api.write_text("def ping() -> int: ...\n", encoding="utf-8")
    note = root / "note.md"
    note.write_text("# Project\n", encoding="utf-8")
    parsers, queries = load_parsers()
    with _embedded_graph(tmp_path / "graph.sqlite") as store:

        def sync() -> str | None:
            GraphUpdater(
                store,
                root,
                parsers,
                queries,
                project_name="proj",
                state_dir=tmp_path / "state",
                skip_embeddings=True,
                python_frontend=cs.PythonFrontend.HEURISTIC,
            ).run()
            row = store.fetch_all(
                cq.CYPHER_PROJECT_CAPTURE, {cs.KEY_PROJECT_NAME: "proj"}
            )[0]
            value = row.get(cs.KEY_PYTHON_FRONTEND)
            return str(value) if value is not None else None

        assert sync() == cs.PythonFrontend.HEURISTIC
        assert sync() == cs.PythonFrontend.HEURISTIC
        note.write_text("# Updated\n", encoding="utf-8")
        assert sync() == cs.PythonFrontend.HEURISTIC
        api.unlink()
        assert sync() is None


def test_cacheless_scoped_edit_requires_saved_settings(tmp_path: Path) -> None:
    store = MagicMock(spec=QueryingIngestorProtocol)
    store.fetch_all.side_effect = RuntimeError("settings unavailable")
    parsers, queries = load_parsers()
    source = tmp_path / "app.py"
    source.write_text("pass")
    updater = GraphUpdater(store, tmp_path, parsers, queries)
    before_write = MagicMock()
    with patch.object(updater, "_hydrate_for_reingest") as hydrate:
        with pytest.raises(ReingestAborted, match="settings unavailable"):
            updater.reingest([source], before_write=before_write)
        hydrate.assert_not_called()
    before_write.assert_not_called()


def _sync_is_locked_out(root: Path) -> bool:
    def attempt() -> bool:
        try:
            with repo_sync_lock(root, "competitor"):
                return False
        except SyncInProgressError:
            return True

    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(attempt).result(timeout=10)


def test_a_scoped_edit_refuses_a_capture_another_sync_replaced(tmp_path: Path) -> None:
    root = tmp_path / "proj"
    root.mkdir()
    source = root / "app.py"
    source.write_text("def f(): pass\ndef g(): f()\n", encoding="utf-8")
    parsers, queries = load_parsers()
    with _embedded_graph(tmp_path / "graph.sqlite") as store:

        def updater(*tokens: str) -> GraphUpdater:
            return GraphUpdater(
                store,
                root,
                parsers,
                queries,
                project_name="proj",
                state_dir=tmp_path / "state",
                skip_embeddings=True,
                capture=resolve_capture(list(tokens)) if tokens else None,
            )

        def calls() -> int:
            return len(store.fetch_all("MATCH ()-[r:CALLS]->() RETURN r.line AS line"))

        updater("all", "-CALLS").run()
        assert calls() == 0
        retained = updater()
        chosen = updater("all", "-CALLS")
        updater("all").run(force=True)
        assert calls() == 1

        source.write_text("def f(): pass\ndef g(): f(); f()\n", encoding="utf-8")
        before_write = MagicMock()
        with pytest.raises(CaptureChangedError, match="project proj captures"):
            retained.reingest([source], before_write=before_write)
        before_write.assert_not_called()
        assert calls() == 1

        # A new updater takes the saved selection; one given its own keeps it.
        # No other sync can save another one between the check and the write.
        locked: list[bool] = []
        updater().reingest(
            [source], before_write=lambda: locked.append(_sync_is_locked_out(root))
        )
        assert locked == [True]
        assert calls() == 2
        chosen.reingest([source])
        assert calls() == 0
