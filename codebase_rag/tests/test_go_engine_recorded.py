"""The Go engine against the answers recorded from Python's Go code.

Every repository the Go tests index to compare the engines on
(`go_recorded.py`) is indexed afresh with every capture group on, and its
project index and stored graph must be the recorded ones, line for line.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag import graph_updater
from codebase_rag.canonical_graph import canonical, difference
from codebase_rag.capture import ALL_ENABLED
from codebase_rag.config import settings
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.index_engine import parse_index_engine
from codebase_rag.language_spec import get_language_for_extension
from codebase_rag.parser_loader import load_parsers
from codebase_rag.tests import go_recorded
from codebase_rag.tests.fake_go_toolchain import needs_go_type_checker
from codebase_rag.tests.go_engine_corpus import RECORDING
from codebase_rag.tests.go_recorded import (
    CORPUS,
    REPOSITORIES,
    TYPE_CHECKED,
)
from codebase_rag.tests.test_go_engine_index import _embedded_graph

L = cs.SupportedLanguage
_PROJECT = "demo"
_INDEX = "index.txt"
_SHOWN = 40
_OTHERS = {
    cs.NodeLabel.PROJECT,
    cs.NodeLabel.PACKAGE,
    cs.NodeLabel.FOLDER,
    cs.NodeLabel.FILE,
    cs.NodeLabel.PATTERN,
}


@pytest.fixture(autouse=True)
def _every_group(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(graph_updater, "default_capture", lambda: ALL_ENABLED)


def _is_gos(line: str) -> bool:
    """Whether a graph's line is no folder, file or pattern, nor an edge to
    one: the walk and the pattern matcher write those, of any language."""
    fields = line.split(cs.REFERENCE_FIELD_SEPARATOR)
    # A node's line names its label; an edge's, its type and its two ends,
    # each by its label and its name.
    label = fields[1 if fields[0] == cs.REFERENCE_NODE_TAG else 4]
    return label not in _OTHERS


def _indexed(repo: Path, scratch: Path, spec: str) -> list[str]:
    parsers, queries = load_parsers()
    written = {
        language
        for path in repo.rglob("*.*")
        if (language := get_language_for_extension(path.suffix)) is not None
    }
    if missing := sorted(written - set(parsers)):
        pytest.skip(f"no parser for {missing}")
    with _embedded_graph(scratch / "graph.sqlite") as ingestor:
        GraphUpdater(
            ingestor=ingestor,
            repo_path=repo,
            parsers=parsers,
            queries=queries,
            project_name=_PROJECT,
            skip_embeddings=True,
            state_dir=scratch / "state",
            handoff_dir=scratch / "handoffs",
            index_engine=parse_index_engine(spec),
        ).run(force=True)
        export = json.loads(
            json.dumps(ingestor.export_graph_to_dict(), ensure_ascii=False)
        )
    index = (scratch / "handoffs" / _INDEX).read_text(encoding=cs.ENCODING_UTF8)
    graph = [line for line in canonical(export, repo) if _is_gos(line)]
    return [*filter(None, index.split("\n")), *graph]


def _hold_to_the_record(name: str, scratch: Path) -> None:
    repo = go_recorded.write_repository(scratch / "repo", name)
    if RECORDING:
        go_recorded.record(name, _indexed(repo, scratch / "python", L.PYTHON))
        return
    expected = go_recorded.answer(name)
    for engine, spec in (("Python", L.PYTHON), ("the engine", f"{L.GO}=rust")):
        differs = difference(expected, _indexed(repo, scratch / engine, spec))
        assert not differs, (
            f"{len(differs)} lines differ, - recorded, + {engine}'s:\n"
            + "\n".join(differs[:_SHOWN])
        )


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


@pytest.mark.skipif(RECORDING, reason="the answers are being recorded")
def test_every_recorded_repository_is_asked() -> None:
    assert go_recorded.recorded() == {*REPOSITORIES, *TYPE_CHECKED, CORPUS}
