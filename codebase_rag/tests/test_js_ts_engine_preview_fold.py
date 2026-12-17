"""The JS/TS preview's fold beside a run or a re-ingest (js_ts_engine.py,
`GraphUpdater._read_js_ts_on_the_engine`).

The fold only compares beside pass 2, so it must never stop the update it
runs in (#3992 review). An extension that holds no fold is found before the
update writes anything; a fold that raises what the extension raises is
dropped at stage 6, on a re-ingest after its deletes. Either way the update
goes on as Python's alone, logs why, keeps no fold, and leaves the graph a
run without the preview leaves.
"""

from __future__ import annotations

from collections.abc import Callable, Generator
from enum import StrEnum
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
_PREVIEW = ",".join(f"{language}=rust" for language in sorted(cs.JS_TS_LANGUAGES))
_PYTHON = cs.IndexEngine.PYTHON.value
# A method no extension's engine holds, asked for in the fold's place.
_NO_FOLD = "js_ts_index_absent"
# What the extension raises where Python raises on a pattern.
_REFUSED = "the fold refused a pattern"


class Failure(StrEnum):
    # The extension holds no fold.
    MISSING = "missing"
    # The fold raises what the extension raises.
    RAISING = "raising"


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

    def watch(self) -> None:
        self.monkeypatch.setattr(
            js_ts_engine, "js_ts_index", self.counting(js_ts_engine.js_ts_index)
        )

    def counting[**P](
        self, original: Callable[P, JsTsIndexParts]
    ) -> Callable[P, JsTsIndexParts]:
        def run(*args: P.args, **kwargs: P.kwargs) -> JsTsIndexParts:
            self.calls += 1
            return original(*args, **kwargs)

        return run

    def raising[**P](
        self, original: Callable[P, JsTsIndexParts]
    ) -> Callable[P, JsTsIndexParts]:
        def run(*args: P.args, **kwargs: P.kwargs) -> JsTsIndexParts:
            self.calls += 1
            raise ValueError(_REFUSED)

        return run

    def fail(self, failure: Failure) -> None:
        match failure:
            case Failure.MISSING:
                # The wrapper's own check reads the same name, so it would
                # raise as an extension without the method does.
                self.monkeypatch.setattr(cs, "EG_RUST_JS_TS_INDEX", _NO_FOLD)
                self.watch()
            case Failure.RAISING:
                self.monkeypatch.setattr(
                    js_ts_engine,
                    "js_ts_index",
                    self.raising(js_ts_engine.js_ts_index),
                )


def _expected_warning(failure: Failure) -> str:
    match failure:
        case Failure.MISSING:
            return ls.JS_TS_PREVIEW_FOLD_MISSING
        case Failure.RAISING:
            return ls.JS_TS_PREVIEW_FOLD_FAILED.format(error=ValueError(_REFUSED))


def _assert_dropped(
    updater: GraphUpdater, fold: _Fold, failure: Failure, logged: list[str]
) -> None:
    assert updater.js_ts_engine_index is None
    assert updater.js_ts_engine_files is None
    assert _expected_warning(failure) in logged
    if failure is Failure.MISSING:
        # Found before the walk was handed on: the fold is never asked.
        assert fold.calls == 0
    else:
        assert fold.calls >= 1


@pytest.mark.parametrize("failure", list(Failure))
def test_a_run_whose_fold_fails_writes_the_graph_python_writes(
    failure: Failure,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    warnings: list[str],
) -> None:
    repo = _repo(tmp_path / "repo")
    python = _Store()
    _updater(repo, tmp_path / "python", _PYTHON, python).run(force=True)
    monkeypatch.setattr(index_engine, "PREVIEW", cs.JS_TS_LANGUAGES)
    fold = _Fold(monkeypatch)
    fold.fail(failure)
    store = _Store()
    updater = _updater(repo, tmp_path / "preview", _PREVIEW, store)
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

    _assert_dropped(updater, fold, failure, warnings)
    if failure is Failure.MISSING:
        assert written_when_warned == [0]
    _assert_same_graph(store, python)


@pytest.mark.parametrize("failure", list(Failure))
def test_a_reingest_whose_fold_fails_writes_the_graph_python_writes(
    failure: Failure,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    warnings: list[str],
) -> None:
    # The re-ingest folds its walk with JS/TS alone on Rust, so the fold is
    # reached after its deletes and rewrites (`_reingest_walk`).
    repo = _repo(tmp_path / "repo")
    python = _Store()
    python_run = _updater(repo, tmp_path / "python", _PYTHON, python)
    python_run.run(force=True)
    monkeypatch.setattr(index_engine, "PREVIEW", cs.JS_TS_LANGUAGES)
    store = _Store()
    updater = _updater(repo, tmp_path / "preview", _PREVIEW, store)
    updater.run(force=True)
    assert updater.js_ts_engine_index is not None
    (repo / "a.js").write_text(_EDITED, encoding=cs.ENCODING_UTF8)
    python_run.reingest([repo / "a.js"])
    fold = _Fold(monkeypatch)
    fold.fail(failure)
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

    _assert_dropped(updater, fold, failure, warnings)
    if failure is Failure.MISSING:
        assert mutated_when_warned == [(False, written)]
    assert store.writes > written
    _assert_same_graph(store, python)
