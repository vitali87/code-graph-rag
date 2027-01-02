"""The Go engine against the answers recorded from Python's Go code.

Every repository `go_recorded.py` holds is indexed afresh with every capture group on, and its
project index and stored graph must be the recorded ones, line for line.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag import graph_updater
from codebase_rag.capture import ALL_ENABLED
from codebase_rag.config import settings
from codebase_rag.tests import go_recorded
from codebase_rag.tests.fake_go_toolchain import needs_go_type_checker
from codebase_rag.tests.go_recorded import (
    CORPUS,
    REPOSITORIES,
    TYPE_CHECKED,
)
from codebase_rag.tests.recorded_answers import GO_ANSWERS, indexed


@pytest.fixture(autouse=True)
def _every_group(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(graph_updater, "default_capture", lambda: ALL_ENABLED)


def _hold_to_the_record(name: str, scratch: Path) -> None:
    repo = go_recorded.write_repository(scratch / "repo", name)
    GO_ANSWERS.hold(name, indexed(repo, scratch))


@pytest.mark.parametrize("name", [*sorted(REPOSITORIES), CORPUS])
def test_the_answers_are_the_recorded_ones(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "GO_FRONTEND", cs.GoFrontend.TREESITTER)
    _hold_to_the_record(name, tmp_path)


@pytest.mark.skipif(sys.platform != "linux", reason="recorded for GOOS=linux")
@pytest.mark.parametrize("name", sorted(TYPE_CHECKED))
def test_the_answers_with_the_type_checker_are_the_recorded_ones(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    needs_go_type_checker()
    monkeypatch.setattr(settings, "GO_FRONTEND", cs.GoFrontend.GOTYPES)
    _hold_to_the_record(name, tmp_path)


@pytest.mark.skipif(GO_ANSWERS.recording, reason="the answers are being recorded")
def test_every_recorded_repository_is_asked() -> None:
    assert GO_ANSWERS.names() == {*REPOSITORIES, *TYPE_CHECKED, CORPUS}
