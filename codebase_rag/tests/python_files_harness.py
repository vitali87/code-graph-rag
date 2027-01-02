"""What each Python file of an indexed repository writes, and what follows from
the functions that one hands to another, on Python's call pass and on the Rust
engine beside it, for `test_python_engine_files.py` and
`test_python_engine_callbacks.py`."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import NamedTuple

import pytest
from tree_sitter import Node

from codebase_rag import constants as cs
from codebase_rag import python_engine
from codebase_rag.engine_frame import PythonLinkedHandle
from codebase_rag.parsers.call_processor import CallProcessor
from codebase_rag.python_engine import PythonEdge
from codebase_rag.tests.js_ts_calls_harness import written_repo
from codebase_rag.tests.python_calls_harness import PROJECT, IndexedCalls, MarkedLines
from codebase_rag.tests.python_edges_harness import (
    SHOWN,
    Corner,
    Size,
    Spec,
    by_target,
    size_of,
    spelled,
)
from codebase_rag.types_defs import GoCallRow, LanguageQueries, PropertyDict
from evals.cgr_graph import _StatefulIngestor

# What one file writes, by the label and the qualified name of the caller.
type ByCaller = dict[tuple[str, str], list[PythonEdge]]


# The name `WrittenFiles.compared` gives what no file writes alone.
FOLLOWED = "what files hand to one another"


def by_caller(rows: Iterable[GoCallRow]) -> ByCaller:
    found: ByCaller = {}
    for label, caller, rel_type, target_label, target, properties in rows:
        edge = PythonEdge(rel_type, target_label, target, dict(properties))
        found.setdefault((label, caller), []).append(edge)
    return found


class EngineFiles(NamedTuple):
    """What the engine writes: for each module, None for one it cannot read,
    and for the functions that one file hands to another."""

    files: dict[str, ByCaller | None]
    followed: ByCaller


def engine_files(
    linked: PythonLinkedHandle,
    foreign_bases: dict[str, list[str]],
    asked: dict[str, dict[tuple[int, int], str]],
) -> EngineFiles:
    files: dict[str, ByCaller | None] = {}

    def written(module_qn: str, rows: list[GoCallRow] | None) -> None:
        files[module_qn] = None if rows is None else by_caller(rows)

    rows, _flows = python_engine.python_file_edges(
        linked, foreign_bases, asked, written
    )
    return EngineFiles(files, by_caller(rows))


class WrittenFiles(IndexedCalls):
    """An indexed repository, with the edges the call pass wrote for each
    Python file, and for the functions the files hand to one another."""

    def __init__(self, repo: Path, scratch: Path) -> None:
        self.files: dict[str, ByCaller] = {}
        self.followed: ByCaller = {}
        self._now: ByCaller | None = None
        super().__init__(repo, scratch, self._record)
        modules = {path: module_qn for module_qn, path in self.paths.items()}
        self.written = {
            modules[repo / path]: edges for path, edges in self.files.items()
        }

    def _record(self, patch: pytest.MonkeyPatch) -> None:
        run = CallProcessor.process_calls_in_file
        follow = CallProcessor.finalize_callable_param_flow
        write = _StatefulIngestor.ensure_relationship_batch

        def ran(
            processor: CallProcessor,
            file_path: Path,
            root_node: Node,
            language: cs.SupportedLanguage,
            queries: dict[cs.SupportedLanguage, LanguageQueries],
            func_class_captures_cache: dict[Path, dict] | None = None,
        ) -> None:
            if language == cs.SupportedLanguage.PYTHON:
                path = file_path.relative_to(self.repo).as_posix()
                self._now = self.files.setdefault(path, {})
            run(
                processor,
                file_path,
                root_node,
                language,
                queries,
                func_class_captures_cache,
            )
            self._now = None

        def wrote(
            ingestor: _StatefulIngestor,
            from_spec: Spec,
            rel_type: str,
            to_spec: Spec,
            properties: PropertyDict | None = None,
        ) -> None:
            if self._now is not None:
                label, _, target = to_spec
                edge = PythonEdge(str(rel_type), str(label), target, properties or {})
                caller, _, name = from_spec
                self._now.setdefault((str(caller), name), []).append(edge)
            write(ingestor, from_spec, rel_type, to_spec, properties)

        def followed(processor: CallProcessor) -> None:
            self._now = self.followed
            follow(processor)
            self._now = None

        patch.setattr(CallProcessor, "process_calls_in_file", ran)
        patch.setattr(CallProcessor, "finalize_callable_param_flow", followed)
        patch.setattr(_StatefulIngestor, "ensure_relationship_batch", wrote)

    def engine(self) -> EngineFiles:
        asked: dict[str, dict[tuple[int, int], str]]
        asked = {module_qn: {} for module_qn in self.written}
        return engine_files(self.linked, self.foreign_bases, asked)

    def compared(self) -> Iterator[tuple[str, ByCaller, ByCaller]]:
        """Each module, with what Python and the engine write, and last
        `FOLLOWED`."""
        found = self.engine()
        for module_qn, python in self.written.items():
            engine = found.files[module_qn]
            assert engine is not None, module_qn
            yield module_qn, python, engine
        yield FOLLOWED, self.followed, found.followed


def assert_same_files(read: WrittenFiles) -> Size:
    written: list[PythonEdge] = []
    differences: list[str] = []
    for module_qn, python, engine in read.compared():
        for caller in {**python, **engine}:
            expected, found = python.get(caller, []), engine.get(caller, [])
            written += expected
            if by_target(expected) != by_target(found):
                shown = [edge for edge in expected if edge not in found]
                extra = [edge for edge in found if edge not in expected]
                differences.append(
                    f"{caller} in {module_qn}, {len(expected)} and {len(found)}:\n"
                    f"  only Python {shown}\n  only the engine {extra}"
                )
    assert not differences, (
        f"{len(differences)} callers write something else on the engine; "
        f"the first {SHOWN}:\n" + "\n".join(differences[:SHOWN])
    )
    return size_of(written)


def file_edges_by_label(read: WrittenFiles) -> dict[str, str]:
    """What the engine writes on each marked line of `a.py`, as `Corner` writes
    it, the caller before a `>` where it is not the module."""
    source = (read.repo / "a.py").read_text(encoding="utf-8")
    labels = MarkedLines(source).labels
    found: dict[str, list[str]] = {label: [] for label in labels.values()}
    module_qn = f"{PROJECT}.a"
    for asked_qn, _, engine in read.compared():
        for (_, name), edges in engine.items() if asked_qn == module_qn else ():
            caller = name.removeprefix(module_qn).lstrip(cs.SEPARATOR_DOT)
            for edge in edges:
                line = edge.properties.get(cs.KEY_LINE, 0)
                if (label := labels.get(int(str(line)) - 1)) is not None:
                    text = spelled(edge)
                    found[label].append(f"{caller}> {text}" if caller else text)
    return {label: ", ".join(sorted(edges)) for label, edges in found.items()}


def assert_file_corner(corner: Corner, scratch: Path) -> None:
    """Python and the engine write the same, and what the corner says."""
    read = WrittenFiles(written_repo(scratch / "repo", corner.files), scratch)

    assert_same_files(read)

    assert file_edges_by_label(read) == dict(corner.writes)
