"""The JS/TS preview where the extension or its fold fails (js_ts_engine.py,
`GraphUpdater._js_ts_preview_ready` and `_hand_back_js_ts_index`).

An extension that does not read the family's files ahead is found before the
update writes anything: the update goes on as Python's alone, logs why, keeps
no fold, and leaves the graph a run without the preview leaves. Past that,
pass 2 parses no JS/TS file, so a fold that raises stops the update, as a
failing pass of Python's does, and the next one starts from what the graph
holds.
"""

from __future__ import annotations

from collections.abc import Callable, Generator
from pathlib import Path

import pytest
from loguru import logger

from codebase_rag import constants as cs
from codebase_rag import index_engine, js_ts_engine
from codebase_rag import logs as ls
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.index_engine import parse_index_engine
from codebase_rag.parser_loader import load_parsers
from codebase_rag.tests.engine_modes import SCRATCH_RUN_KEY
from codebase_rag.tests.js_ts_calls_harness import SELECTION
from codebase_rag.types_defs import JsTsIndexParts, PropertyDict, PropertyValue
from evals.cgr_graph import _StatefulIngestor

_PROJECT = "proj"
_FILES = {
    "a.js": "import { b } from './b.js';\nexport function a() { return b(); }\n",
    "b.js": "export function b() { return 1; }\nexport class B {}\n",
    "c.ts": (
        "import { B } from './b.js';\n"
        "export class C extends B { m(): number { return 1; } }\n"
    ),
}
_EDITED = (
    "import { b } from './b.js';\n"
    "export function a() { return b() + 1; }\n"
    "export function more() { return a(); }\n"
)
_PYTHON = cs.IndexEngine.PYTHON.value
# A method no extension's engine holds, asked for in the fold's place.
_NO_FOLD = "js_ts_index_absent"
# What the extension raises where Python raises on a pattern.
_REFUSED = "the fold refused a pattern"


class _Store(_StatefulIngestor):
    """The graph store, counting what reaches it."""

    def __init__(self) -> None:
        super().__init__()
        self.writes = 0

    def ensure_node_batch(self, label: str, properties: PropertyDict) -> None:
        self.writes += 1
        super().ensure_node_batch(label, properties)

    def ensure_relationship_batch(
        self,
        from_spec: tuple[str, str, PropertyValue],
        rel_type: str,
        to_spec: tuple[str, str, PropertyValue],
        properties: PropertyDict | None = None,
    ) -> None:
        self.writes += 1
        super().ensure_relationship_batch(from_spec, rel_type, to_spec, properties)

    def execute_write(self, query: str, params: PropertyDict | None = None) -> None:
        self.writes += 1
        super().execute_write(query, params)


def _repo(root: Path) -> Path:
    for rel, text in _FILES.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding=cs.ENCODING_UTF8)
    return root


def _updater(repo: Path, state: Path, selection: str, store: _Store) -> GraphUpdater:
    parsers, queries = load_parsers()
    if not cs.JS_TS_LANGUAGES <= set(parsers):
        pytest.skip("the JS/TS parsers are not available")
    return GraphUpdater(
        ingestor=store,
        repo_path=repo,
        parsers=parsers,
        queries=queries,
        project_name=_PROJECT,
        skip_embeddings=True,
        state_dir=state,
        index_engine=parse_index_engine(selection),
    )


def _nodes(store: _Store) -> dict[tuple[str, str], PropertyDict]:
    """The store's nodes but the time each run synced at."""
    return {
        (label, str(uid)): {
            key: value for key, value in props.items() if key != cs.KEY_LAST_SYNCED_AT
        }
        for (label, uid), props in store.nodes.items()
    }


def _assert_same_graph(store: _Store, python: _Store) -> None:
    assert _nodes(store) == _nodes(python)
    assert store.edge_props == python.edge_props
    assert store.keyed_edges == python.keyed_edges


@pytest.fixture
def warnings() -> Generator[list[str]]:
    """The warnings the updaters log, but those of the scratch runs
    `--engine-mode both` makes beside them."""
    logged: list[str] = []
    sink = logger.add(
        lambda message: logged.append(message.record["message"]),
        level="WARNING",
        filter=lambda record: SCRATCH_RUN_KEY not in record["extra"],
    )
    yield logged
    logger.remove(sink)


class _Fold:
    """The fold's calls, and the failure each test puts in its place."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.monkeypatch = monkeypatch
        self.calls = 0

    def missing(self) -> None:
        # The wrapper's own check reads the same name, so it would raise as
        # an extension without the method does.
        self.monkeypatch.setattr(cs, "EG_RUST_JS_TS_INDEX", _NO_FOLD)
        self._in_place(raising=False)

    def raising(self) -> None:
        self._in_place(raising=True)

    def _in_place(self, raising: bool) -> None:
        self.monkeypatch.setattr(
            js_ts_engine,
            "js_ts_index",
            self._counted(js_ts_engine.js_ts_index, raising),
        )

    def _counted[**P](
        self, original: Callable[P, JsTsIndexParts], raising: bool
    ) -> Callable[P, JsTsIndexParts]:
        def run(*args: P.args, **kwargs: P.kwargs) -> JsTsIndexParts:
            self.calls += 1
            if raising:
                raise ValueError(_REFUSED)
            return original(*args, **kwargs)

        return run


def _assert_dropped(updater: GraphUpdater, fold: _Fold, logged: list[str]) -> None:
    assert updater.js_ts_engine_index is None
    assert updater.js_ts_engine_files is None
    assert ls.JS_TS_PREVIEW_FOLD_MISSING in logged
    # Found before a file was read ahead: the fold is never asked.
    assert fold.calls == 0


def test_a_run_without_the_fold_writes_the_graph_python_writes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    warnings: list[str],
) -> None:
    repo = _repo(tmp_path / "repo")
    python = _Store()
    _updater(repo, tmp_path / "python", _PYTHON, python).run(force=True)
    monkeypatch.setattr(index_engine, "PREVIEW", cs.JS_TS_LANGUAGES)
    fold = _Fold(monkeypatch)
    fold.missing()
    store = _Store()
    updater = _updater(repo, tmp_path / "preview", SELECTION, store)
    written_when_warned: list[int] = []
    logger_sink = logger.add(
        lambda _message: written_when_warned.append(store.writes),
        level="WARNING",
        filter=lambda record: (
            record["message"] == ls.JS_TS_PREVIEW_FOLD_MISSING
            and SCRATCH_RUN_KEY not in record["extra"]
        ),
    )

    try:
        updater.run(force=True)
    finally:
        logger.remove(logger_sink)

    _assert_dropped(updater, fold, warnings)
    assert written_when_warned == [0]
    _assert_same_graph(store, python)


def test_a_reingest_without_the_fold_writes_the_graph_python_writes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    warnings: list[str],
) -> None:
    repo = _repo(tmp_path / "repo")
    python = _Store()
    python_run = _updater(repo, tmp_path / "python", _PYTHON, python)
    python_run.run(force=True)
    monkeypatch.setattr(index_engine, "PREVIEW", cs.JS_TS_LANGUAGES)
    store = _Store()
    updater = _updater(repo, tmp_path / "preview", SELECTION, store)
    updater.run(force=True)
    assert updater.js_ts_engine_index is not None
    (repo / "a.js").write_text(_EDITED, encoding=cs.ENCODING_UTF8)
    python_run.reingest([repo / "a.js"])
    fold = _Fold(monkeypatch)
    fold.missing()
    written = store.writes
    mutated_when_warned: list[tuple[bool, int]] = []
    logger_sink = logger.add(
        lambda _message: mutated_when_warned.append(
            (updater.reingest_mutated, store.writes)
        ),
        level="WARNING",
        filter=lambda record: (
            record["message"] == ls.JS_TS_PREVIEW_FOLD_MISSING
            and SCRATCH_RUN_KEY not in record["extra"]
        ),
    )

    try:
        updater.reingest([repo / "a.js"])
    finally:
        logger.remove(logger_sink)

    _assert_dropped(updater, fold, warnings)
    assert mutated_when_warned == [(False, written)]
    assert store.writes > written
    _assert_same_graph(store, python)


@pytest.mark.parametrize("held", [False, True], ids=["new_updater", "held"])
@pytest.mark.parametrize("first", [True, False], ids=["full", "sync"])
def test_a_run_whose_fold_raises_stops_and_the_next_one_mends_the_graph(
    first: bool, held: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # No pass of Python's read the family's files, so there is nothing to go
    # on with. The run does not end, and the next takes its files as not
    # indexed.
    repo = _repo(tmp_path / "repo")
    monkeypatch.setattr(index_engine, "PREVIEW", cs.JS_TS_LANGUAGES)
    store = _Store()
    updater = _updater(repo, tmp_path / "preview", SELECTION, store)
    if not first:
        updater.run(force=True)
        (repo / "a.js").write_text(_EDITED, encoding=cs.ENCODING_UTF8)
    with monkeypatch.context() as patch:
        fold = _Fold(patch)
        fold.raising()
        with pytest.raises(ValueError, match=_REFUSED):
            updater.run()
        assert fold.calls

    if not held:
        updater = _updater(repo, tmp_path / "preview", SELECTION, store)
    updater.run()

    python = _Store()
    _updater(repo, tmp_path / "python", _PYTHON, python).run(force=True)
    _assert_same_graph(store, python)


def test_a_reingest_whose_fold_raises_stops_and_a_run_mends_the_graph(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Reached after the re-ingest's deletes, so the graph lacks the file
    # until a run reads it again, as after a re-ingest any pass stops.
    repo = _repo(tmp_path / "repo")
    monkeypatch.setattr(index_engine, "PREVIEW", cs.JS_TS_LANGUAGES)
    store = _Store()
    updater = _updater(repo, tmp_path / "preview", SELECTION, store)
    updater.run(force=True)
    (repo / "a.js").write_text(_EDITED, encoding=cs.ENCODING_UTF8)
    with monkeypatch.context() as patch:
        _Fold(patch).raising()
        with pytest.raises(ValueError, match=_REFUSED):
            updater.reingest([repo / "a.js"])
    assert updater.reingest_mutated

    updater.run()

    python = _Store()
    _updater(repo, tmp_path / "python", _PYTHON, python).run(force=True)
    _assert_same_graph(store, python)
