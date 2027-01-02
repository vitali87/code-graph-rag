"""A repository indexed on Python's call pass with the engine's fold of the same
files beside it, for the tests that hold what the engine says of its calls to
what the call pass decided (`test_python_engine_callees.py`,
`test_python_engine_reached.py`)."""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.engine_frame import PythonLinkedHandle
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.call_resolver import CallResolver, NameMatch
from codebase_rag.python_engine import PythonCallee
from codebase_rag.tests.python_engine_beside import fold_beside_pass_2
from evals.cgr_graph import _StatefulIngestor

PROJECT = "demo"
_MARKS: dict[str, str] = {
    cs.EdgeResolution.EXACT: "",
    cs.EdgeResolution.OVERLOAD: "+",
}
_MARKED = re.compile(r"#\s*(?P<label>\w+)$", re.MULTILINE)


class IndexedCalls:
    """What the engine is asked of an indexed repository; `record` patches the
    call pass so that it notes its decisions."""

    def __init__(
        self, repo: Path, scratch: Path, record: Callable[[pytest.MonkeyPatch], None]
    ) -> None:
        self.repo = repo
        parsers, queries = load_parsers()
        with pytest.MonkeyPatch.context() as patch:
            # Before the updater is made, which takes its languages' engines.
            fold_beside_pass_2(patch)
            updater = GraphUpdater(
                ingestor=_StatefulIngestor(),
                repo_path=repo,
                parsers=parsers,
                queries=queries,
                project_name=PROJECT,
                skip_embeddings=True,
                state_dir=scratch / "state",
            )
            record(patch)
            updater.run(force=True)
        index = updater.python_engine_index
        assert index is not None, "the run did not reach stage 6"
        self.linked: PythonLinkedHandle = index.linked
        self.processor = updater.factory.call_processor
        self.resolver = self.processor._resolver
        self.paths = updater.factory.definition_processor.module_qn_to_file_path
        self.foreign_bases = {
            class_qn: bases
            for class_qn, bases in self.resolver.class_inheritance.items()
            if self.resolver._module_language(class_qn) != cs.SupportedLanguage.PYTHON
        }


def callee_of(found: tuple[str, str] | None, resolver: CallResolver) -> PythonCallee:
    """A definition the call pass found, and how sure it is of it."""
    verdict = resolver.last_verdict
    callee = None if found is None else (str(found[0]), found[1])
    if isinstance(verdict, NameMatch):
        return PythonCallee(
            callee, cs.EdgeResolution.HEURISTIC, (verdict.target, verdict.candidates)
        )
    return PythonCallee(callee, verdict, None)


def spelled(answer: PythonCallee) -> str | None:
    """A definition without the project's name, `?` after it for a guess and
    `+` after one of several."""
    if answer.callee is None:
        return None
    mark = _MARKS.get(answer.resolution, "?")
    return answer.callee[1].removeprefix(f"{PROJECT}.") + mark


class MarkedLines:
    """The lines of a source that end with a comment of one word: `labels` by
    their number, which starts at 0."""

    def __init__(self, source: str) -> None:
        lines = source.encode().splitlines(keepends=True)
        self._ends = [sum(map(len, lines[: at + 1])) for at in range(len(lines))]
        self.labels = {
            source.count("\n", 0, mark.start()): mark["label"]
            for mark in _MARKED.finditer(source)
        }

    def label_at(self, byte: int) -> str | None:
        line = next(at for at, end in enumerate(self._ends) if byte < end)
        return self.labels.get(line)
