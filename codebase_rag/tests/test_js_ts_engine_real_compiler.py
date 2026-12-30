"""JavaScript and TypeScript indexed with the real TypeScript compiler's
answers, against those recorded from Python's code for them.

`js_ts_recorded.py` holds the repositories. The other recorded answers stand
in for the compiler; these two run it, so they are held here only where
`CGR_TEST_TYPESCRIPT` names the release the frontend pins, as one CI job does.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag import graph_updater
from codebase_rag.capture import ALL_ENABLED
from codebase_rag.config import settings
from codebase_rag.parsers.ts_frontend import frontend as ts
from codebase_rag.tests.js_ts_recorded import REALLY_COMPILED
from codebase_rag.tests.test_js_ts_engine_recorded import (
    ENGINES,
    hold_to_the_record,
)


@ENGINES
@pytest.mark.parametrize("name", sorted(REALLY_COMPILED))
def test_the_answers_with_the_real_compiler_are_the_recorded_ones(
    name: str, _engine: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not (path := os.environ.get("CGR_TEST_TYPESCRIPT")):
        pytest.skip("Set CGR_TEST_TYPESCRIPT to the pinned lib/typescript.js")
    monkeypatch.setattr(ts, "_compiler", lambda: Path(path))
    monkeypatch.setattr(settings, "TS_FRONTEND", cs.TsFrontend.AUTO)
    monkeypatch.setattr(settings, "CGR_HOME", tmp_path / "cache")
    monkeypatch.setattr(graph_updater, "default_capture", lambda: ALL_ENABLED)

    hold_to_the_record(name, REALLY_COMPILED[name], tmp_path)
