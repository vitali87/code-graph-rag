"""JS/TS where the extension or its fold fails (js_ts_engine.py,
`GraphUpdater._hand_back_js_ts_index`).

Pass 2 parses no JS/TS file, so an extension that has no fold, or one whose
fold raises, stops the update, as any failing pass does, and the next one
starts from what the graph holds.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag import exceptions as ex
from codebase_rag import js_ts_engine
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.types_defs import JsTsIndexParts, PropertyDict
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
# A method no extension's engine holds, asked for in the fold's place.
_NO_FOLD = "js_ts_index_absent"
# What the extension raises where Python raises on a pattern.
_REFUSED = "the fold refused a pattern"


def _repo(root: Path) -> Path:
    for rel, text in _FILES.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding=cs.ENCODING_UTF8)
    return root


def _updater(repo: Path, state: Path, store: _StatefulIngestor) -> GraphUpdater:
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
    )


def _nodes(store: _StatefulIngestor) -> dict[tuple[str, str], PropertyDict]:
    """The store's nodes but the time each run synced at."""
    return {
        (label, str(uid)): {
            key: value for key, value in props.items() if key != cs.KEY_LAST_SYNCED_AT
        }
        for (label, uid), props in store.nodes.items()
    }


def _assert_same_graph(store: _StatefulIngestor, fresh: _StatefulIngestor) -> None:
    assert _nodes(store) == _nodes(fresh)
    assert store.edge_props == fresh.edge_props
    assert store.keyed_edges == fresh.keyed_edges


class _Fold:
    """The fold's calls, each of which raises."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.calls = 0
        monkeypatch.setattr(
            js_ts_engine, "js_ts_index", self._raising(js_ts_engine.js_ts_index)
        )

    def _raising[**P](
        self, original: Callable[P, JsTsIndexParts]
    ) -> Callable[P, JsTsIndexParts]:
        def run(*args: P.args, **kwargs: P.kwargs) -> JsTsIndexParts:
            self.calls += 1
            raise ValueError(_REFUSED)

        return run


def test_an_extension_without_the_fold_stops_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repo(tmp_path / "repo")
    store = _StatefulIngestor()
    monkeypatch.setattr(cs, "EG_RUST_JS_TS_INDEX", _NO_FOLD)

    updater = _updater(repo, tmp_path / "state", store)

    with pytest.raises(RuntimeError, match=re.escape(ex.JS_TS_ENGINE_MISSING)):
        updater.run(force=True)


@pytest.mark.parametrize("held", [False, True], ids=["new_updater", "held"])
@pytest.mark.parametrize("first", [True, False], ids=["full", "sync"])
def test_a_run_whose_fold_raises_stops_and_the_next_one_mends_the_graph(
    first: bool, held: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The run does not end, and the next takes its files as not indexed.
    repo = _repo(tmp_path / "repo")
    store = _StatefulIngestor()
    updater = _updater(repo, tmp_path / "state", store)
    if not first:
        updater.run(force=True)
        (repo / "a.js").write_text(_EDITED, encoding=cs.ENCODING_UTF8)
    with monkeypatch.context() as patch:
        fold = _Fold(patch)
        with pytest.raises(ValueError, match=_REFUSED):
            updater.run()
        assert fold.calls

    if not held:
        updater = _updater(repo, tmp_path / "state", store)
    updater.run()

    fresh = _StatefulIngestor()
    _updater(repo, tmp_path / "fresh", fresh).run(force=True)
    _assert_same_graph(store, fresh)


def test_a_reingest_whose_fold_raises_stops_and_a_run_mends_the_graph(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Reached after the re-ingest's deletes, so the graph lacks the file
    # until a run reads it again, as after a re-ingest any pass stops.
    repo = _repo(tmp_path / "repo")
    store = _StatefulIngestor()
    updater = _updater(repo, tmp_path / "state", store)
    updater.run(force=True)
    (repo / "a.js").write_text(_EDITED, encoding=cs.ENCODING_UTF8)
    with monkeypatch.context() as patch:
        _Fold(patch)
        with pytest.raises(ValueError, match=_REFUSED):
            updater.reingest([repo / "a.js"])
    assert updater.reingest_mutated

    updater.run()

    fresh = _StatefulIngestor()
    _updater(repo, tmp_path / "fresh", fresh).run(force=True)
    _assert_same_graph(store, fresh)
