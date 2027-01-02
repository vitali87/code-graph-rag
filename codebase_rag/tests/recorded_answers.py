"""What cgr answered on the repositories a language's tests index, held in
files while two engines indexed the language, so that the one left can be held
to them (docs/reports/PHASE3_GO.md, section 6).

An `Answers` is one language's folder of `fixtures`: a file for each
repository, holding the lines of its project index (`index.txt`) but its
header, and those of its stored graph as `canonical_graph.py` writes them, but
for the folders, files and patterns, which no code of the language writes.
`go_recorded.py` and `js_ts_recorded.py` say which repositories those are.

Setting the folder's variable (`CGR_RECORD_GO_ANSWERS=1`) makes a test that
would hold the engine to an answer write it instead.
"""

from __future__ import annotations

import base64
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import NamedTuple

import pytest

from codebase_rag import constants as cs
from codebase_rag.canonical_graph import (
    canonical,
    difference,
    read_graph,
    write_graph,
)
from codebase_rag.graph_dialects import DIALECT_SQLITE, get_dialect
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.language_spec import get_language_for_extension
from codebase_rag.parser_loader import load_parsers
from codebase_rag.services.graph_service import MemgraphIngestor

_FIXTURES = Path(__file__).parents[2] / "fixtures"
_PROJECT = "demo"
_INDEX = "index.txt"
_SOURCES = "sources.json"
_SUFFIX = ".txt"
_BYTES = "base64"
_SHOWN = 40
_OTHERS = {
    cs.NodeLabel.PROJECT,
    cs.NodeLabel.PACKAGE,
    cs.NodeLabel.FOLDER,
    cs.NodeLabel.FILE,
    cs.NodeLabel.PATTERN,
}


class Answers(NamedTuple):
    """The folder the answers are in, and the variable that records them."""

    folder: Path
    variable: str

    @property
    def recording(self) -> bool:
        return bool(os.environ.get(self.variable))

    def names(self) -> set[str]:
        """The repositories an answer is held for."""
        return {
            path.relative_to(self.folder).with_suffix("").as_posix()
            for path in self.folder.rglob(f"*{_SUFFIX}")
        }

    def hold(self, name: str, found: list[str]) -> None:
        """Fails where `found` is not the answer held for `name`, or records
        it as the answer."""
        path = self.folder / f"{name}{_SUFFIX}"
        if self.recording:
            path.parent.mkdir(parents=True, exist_ok=True)
            write_graph(path, found)
            return
        differs = difference(read_graph(path), found)
        assert not differs, (
            f"{len(differs)} lines differ, - recorded, + the engine's:\n"
            + "\n".join(differs[:_SHOWN])
        )

    def sources(self) -> dict[str, str | bytes]:
        """The files of the language's corpus, as they were when recorded: the
        tests they were taken from go on changing."""
        held = json.loads((self.folder / _SOURCES).read_text(cs.ENCODING_UTF8))
        return {
            rel: source if isinstance(source, str) else base64.b64decode(source[_BYTES])
            for rel, source in held.items()
        }

    def record_sources(self, files: Mapping[str, str]) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.folder / _SOURCES).write_text(
            json.dumps(dict(files), indent=0, ensure_ascii=False) + "\n",
            encoding=cs.ENCODING_UTF8,
            newline="\n",
        )


GO_ANSWERS = Answers(_FIXTURES / "go_answers", "CGR_RECORD_GO_ANSWERS")
JS_TS_ANSWERS = Answers(_FIXTURES / "js_ts_answers", "CGR_RECORD_JS_TS_ANSWERS")


def write_files(root: Path, files: Mapping[str, str | bytes]) -> Path:
    """`files` at `root`, byte for byte the recorded ones: their text keeps its
    line ends on Windows too, as the hashes and spans in the answers are of
    its bytes."""
    for rel, source in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(
            source if isinstance(source, bytes) else source.encode(cs.ENCODING_UTF8)
        )
    return root


def _is_the_languages(line: str) -> bool:
    """Whether a graph's line is no folder, file or pattern, nor an edge to
    one: the walk and the pattern matcher write those, of any language."""
    fields = line.split(cs.REFERENCE_FIELD_SEPARATOR)
    # A node's line names its label; an edge's, its type and its two ends,
    # each by its label and its name.
    label = fields[1 if fields[0] == cs.REFERENCE_NODE_TAG else 4]
    return label not in _OTHERS


def indexed(repo: Path, scratch: Path) -> list[str]:
    """What cgr answers on `repo`, indexed afresh, as the files hold it."""
    parsers, queries = load_parsers()
    written = {
        language
        for path in repo.rglob("*.*")
        if (language := get_language_for_extension(path.suffix)) is not None
    }
    if missing := sorted(written - set(parsers)):
        pytest.skip(f"no parser for {missing}")
    with MemgraphIngestor(
        host="unused",
        port=0,
        dialect=get_dialect(DIALECT_SQLITE),
        sqlite_path=str(scratch / "graph.sqlite"),
    ) as ingestor:
        ingestor.ensure_constraints()
        GraphUpdater(
            ingestor=ingestor,
            repo_path=repo,
            parsers=parsers,
            queries=queries,
            project_name=_PROJECT,
            skip_embeddings=True,
            state_dir=scratch / "state",
            handoff_dir=scratch / "handoffs",
        ).run(force=True)
        export = json.loads(
            json.dumps(ingestor.export_graph_to_dict(), ensure_ascii=False)
        )
    index = (scratch / "handoffs" / _INDEX).read_text(encoding=cs.ENCODING_UTF8)
    graph = [line for line in canonical(export, repo) if _is_the_languages(line)]
    # The first line names the file's format, which `test_handoff.py` holds: a
    # new section for another language is no new answer about this one.
    _, *rows = index.split("\n")
    return [*filter(None, rows), *graph]
