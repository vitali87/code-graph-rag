"""What a run on the Rust engine keeps of what the engine hands it for JS/TS.

The fold hands over every file's tables and every definition's rows. Kept to
the end of the run, they made a run on Rust take twice the memory of one on
Python's engine (React's repository: 2.0 GB against 1.0 GB). So the run lets
go of them once its own tables hold them, no fold hands over what only the
comparisons with Python's run read, and the names the engine's rows repeat
are one string each. The rows of the definitions and of the calls are made
Python's one file at a time: VS Code's, 17,000 files' at once, took more than
13 GB.
"""

from __future__ import annotations

import gc
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag import go_engine, js_ts_engine, js_ts_hand_back
from codebase_rag import types_defs as td
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.index_engine import parse_index_engine
from codebase_rag.parser_loader import load_parsers
from codebase_rag.services import IngestorProtocol
from codebase_rag.tests.js_ts_calls_harness import SELECTION, written_repo
from codebase_rag.tests.test_js_ts_engine_definition_props import Read
from evals.cgr_graph import _StatefulIngestor

_PROJECT = "kept-by-the-run"
_FILES = {
    "shapes.ts": (
        "export interface Shape { area(): number }\n"
        "/** A square. */\n"
        "export class Square implements Shape {\n"
        "  constructor(private side: number) {}\n"
        "  area(): number { return this.side * this.side; }\n"
        "}\n"
        "export function unit(): Shape { return new Square(1); }\n"
    ),
    "main.js": (
        "import { Square } from './shapes';\n"
        "export function total(sides) {\n"
        "  return sides.map((side) => new Square(side).area());\n"
        "}\n"
        "export default total;\n"
    ),
}


def _folded() -> list[str]:
    """The files of this module's repository that a live `JsTsFoldedFile` is
    about: other tests' runs may still hold theirs."""
    gc.collect()
    return sorted(
        found.file.path
        for found in gc.get_objects()
        if isinstance(found, td.JsTsFoldedFile) and found.module_qn.startswith(_PROJECT)
    )


def _rows_of() -> set[str]:
    """The modules of this module's repository that a live row of a definition
    or of a call is about."""
    found: set[str] = set()
    for held in gc.get_objects():
        if isinstance(held, td.GoDefinitionRow):
            found.add(held.qualified_name)
        elif isinstance(held, td.JsTsFileEdges):
            found.update(start for _label, start, *_ in held.rows)
    return {
        ".".join(name.split(".")[:2])
        for name in found
        if name.startswith(f"{_PROJECT}.")
    }


def _updater(repo: Path, state: Path) -> GraphUpdater:
    parsers, queries = load_parsers()
    return GraphUpdater(
        ingestor=_StatefulIngestor(),
        repo_path=repo,
        parsers=parsers,
        queries=queries,
        project_name=_PROJECT,
        state_dir=state,
        index_engine=parse_index_engine(SELECTION),
    )


class TestTheRunLetsGoOfWhatItsTablesHold:
    def test_by_the_time_its_calls_are_read(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        repo = written_repo(tmp_path / "repo", _FILES)
        held: list[tuple[list[str], set[str]]] = []
        calls = GraphUpdater._run_js_ts_calls_on_the_engine

        def noting(
            updater: GraphUpdater,
            files: Iterable[tuple[Path, cs.SupportedLanguage]],
        ) -> bool:
            held.append((_folded(), _rows_of()))
            return calls(updater, files)

        monkeypatch.setattr(GraphUpdater, "_run_js_ts_calls_on_the_engine", noting)
        updater = _updater(repo, tmp_path / "state")

        updater.run(force=True)

        assert held
        assert all(kept == ([], set()) for kept in held), held
        # What the call pass asks with is all that stays.
        assert updater.js_ts_engine_files is not None
        assert sorted(read.path for read in updater.js_ts_engine_files) == sorted(
            _FILES
        )

    def test_one_file_after_another(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        repo = written_repo(tmp_path / "repo", _FILES)
        both = {f"{_PROJECT}.{Path(name).stem}" for name in _FILES}
        written: dict[str, list[set[str]]] = {"definitions": [], "calls": []}
        write_rows = js_ts_engine.write_definition_rows
        write_calls = js_ts_engine.CallWriter.write

        def rows(
            found: Sequence[td.JsTsFileRows],
            file_props: Mapping[str, go_engine.GoFileProps],
            sink: IngestorProtocol,
        ) -> None:
            class Watching:
                def ensure_node_batch(
                    self, label: str, properties: td.PropertyDict
                ) -> None:
                    written["definitions"].append(_rows_of())
                    sink.ensure_node_batch(label, properties)

                ensure_relationship_batch = sink.ensure_relationship_batch

            write_rows(found, file_props, Watching())

        def calls(
            writer: js_ts_engine.CallWriter, module_qn: str, edges: td.JsTsFileEdges
        ) -> None:
            written["calls"].append(_rows_of())
            write_calls(writer, module_qn, edges)

        monkeypatch.setattr(js_ts_engine, "write_definition_rows", rows)
        monkeypatch.setattr(js_ts_engine.CallWriter, "write", calls)

        _updater(repo, tmp_path / "state").run(force=True)

        for kind, alive in written.items():
            assert set().union(*alive) == both, kind
            assert all(len(modules) <= 1 for modules in alive), (kind, alive)


def _shared(rows: Iterable[td.GoDefinitionRow]) -> bool:
    """Whether each property's key is one string, whichever row it is on."""
    keys = [key for row in rows for key in row.properties]
    assert len(keys) > len(set(keys))
    return len({id(key) for key in keys}) == len(set(keys))


class TestTheFoldHandsOverNoMoreThanARunReads:
    @pytest.fixture
    def folded(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> list[td.JsTsIndexParts]:
        """What a run's own folds handed it."""
        found: list[td.JsTsIndexParts] = []
        hand_back = js_ts_hand_back.hand_back

        def recorded(
            parts: td.JsTsIndexParts,
            reparsed: Collection[str],
            into: js_ts_hand_back.JsTsTables,
        ) -> None:
            found.append(parts)
            hand_back(parts, reparsed, into)

        monkeypatch.setattr(js_ts_hand_back, "hand_back", recorded)
        repo = written_repo(tmp_path / "repo", _FILES)
        _updater(repo, tmp_path / "state").run(force=True)
        assert found
        return found

    def test_a_files_own_rows_come_with_the_index_alone(
        self, folded: list[td.JsTsIndexParts], tmp_path: Path
    ) -> None:
        # A run writes the rows of `JsTsIndexParts.rows`, which hold the same
        # nodes: handed over twice they were half of what the fold made.
        compared = Read(tmp_path / "repo", tmp_path / "read").fold_again()

        assert all(file.file.rows for file in compared.files)
        assert all(not file.file.rows for parts in folded for file in parts.files)
        assert all(rows.nodes for parts in folded for rows in parts.rows)

    def test_the_names_its_rows_repeat_are_one_string_each(
        self, folded: list[td.JsTsIndexParts]
    ) -> None:
        assert _shared(row for file in folded[-1].rows for row in file.nodes)


def test_the_names_gos_rows_repeat_are_one_string_each(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = written_repo(
        tmp_path / "repo",
        {
            "go.mod": "module example.com/kept\n",
            "kept.go": "package kept\n\nfunc One() {}\n\nfunc Two() { One() }\n",
        },
    )
    written: list[td.GoDefinitionRow] = []
    write = go_engine.write_definition_rows

    def recorded(
        found: Sequence[go_engine.GoDefinitionRows],
        file_props: Mapping[str, go_engine.GoFileProps],
        sink: IngestorProtocol,
        then: Callable[[frozenset[tuple[str, str]], frozenset[str]], None]
        | None = None,
    ) -> frozenset[tuple[str, str]]:
        written.extend(row for file in found for row in file.nodes)
        return write(found, file_props, sink, then)

    monkeypatch.setattr(go_engine, "write_definition_rows", recorded)
    _updater(repo, tmp_path / "state").run(force=True)

    assert _shared(written)
