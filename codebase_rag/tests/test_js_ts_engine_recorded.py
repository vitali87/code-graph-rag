"""JavaScript and TypeScript against the answers recorded from Python's code
for them.

Every repository `js_ts_recorded.py` holds is indexed afresh with every
capture group on, and its project index and stored graph must be the recorded
ones, line for line.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from codebase_rag import graph_updater
from codebase_rag.capture import ALL_ENABLED
from codebase_rag.tests.engine_modes import not_compared
from codebase_rag.tests.js_ts_calls_harness import ON_PYTHON, SELECTION
from codebase_rag.tests.js_ts_recorded import (
    COMPILED,
    CORPUS,
    REALLY_COMPILED,
    REPOSITORIES,
    Files,
    corpus_sources,
)
from codebase_rag.tests.recorded_answers import JS_TS_ANSWERS, indexed, write_files
from codebase_rag.tests.test_js_ts_engine_compiler_links import _answering
from codebase_rag.tests.test_js_ts_engine_resolution import RESOLUTION, RESOLVED

# Both engines while Python still indexes JavaScript and TypeScript, which is
# what the answers are recorded from.
ENGINES = pytest.mark.parametrize(
    "_engine",
    [
        pytest.param("python", marks=pytest.mark.index_engine(ON_PYTHON)),
        pytest.param("rust", marks=pytest.mark.index_engine(SELECTION)),
    ][: 1 if JS_TS_ANSWERS.recording else 2],
)


@pytest.fixture(autouse=True)
def _every_group(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(graph_updater, "default_capture", lambda: ALL_ENABLED)


def hold_to_the_record(name: str, files: Files, scratch: Path) -> None:
    repo = write_files(scratch / "repo", files)
    # Each engine is held to the record here, so `--engine-mode both` has
    # nothing to add.
    with not_compared():
        found = indexed(repo, scratch)
    JS_TS_ANSWERS.hold(name, found)


@ENGINES
@pytest.mark.parametrize("name", [*sorted(REPOSITORIES), CORPUS])
def test_the_answers_are_the_recorded_ones(
    name: str, _engine: str, tmp_path: Path
) -> None:
    files = corpus_sources() if name == CORPUS else REPOSITORIES[name]

    hold_to_the_record(name, files, tmp_path)


@ENGINES
@pytest.mark.parametrize("name", sorted(COMPILED))
def test_the_answers_with_the_compilers_are_the_recorded_ones(
    name: str, _engine: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files, facts = COMPILED[name]
    _answering(monkeypatch, facts())

    hold_to_the_record(name, files, tmp_path)


@pytest.mark.skipif(JS_TS_ANSWERS.recording, reason="the answers are being recorded")
def test_every_recorded_repository_is_asked() -> None:
    assert JS_TS_ANSWERS.names() == {
        *REPOSITORIES,
        *COMPILED,
        *REALLY_COMPILED,
        *(f"{RESOLUTION}/{name}" for name in RESOLVED),
        CORPUS,
    }
