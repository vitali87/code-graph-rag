"""What each Python file of an indexed repository writes, and what follows from
the functions that one hands to another, on Python's call pass and on the Rust
engine beside it, for `test_python_engine_files.py` and
`test_python_engine_callbacks.py`."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import NamedTuple

import pytest
from tree_sitter import Node

from codebase_rag import constants as cs
from codebase_rag import python_engine
from codebase_rag.engine_frame import PythonFlowsHandle, PythonLinkedHandle
from codebase_rag.go_engine import StringCallNames
from codebase_rag.parsers.call_processor import CallProcessor
from codebase_rag.parsers.import_processor import ImportProcessor
from codebase_rag.python_engine import PythonCalledName, PythonEdge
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
from codebase_rag.types_defs import (
    GoCallRow,
    LanguageQueries,
    PropertyDict,
    PythonFileCalls,
)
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


class Kept(NamedTuple):
    """What the run keeps of a file whose calls were walked, beside its
    edges (`PythonFileCalls`)."""

    awaited: set[str]
    missed: set[str]
    constructors: dict[str, tuple[tuple[str, ...], tuple[tuple[str, str], ...]]]
    made_with: set[tuple[str, int | str]]

    def entries(self) -> tuple[set[str], set[str], set[str], set[str]]:
        """Each part with its entries spelled out."""
        constructors = {str(one) for one in self.constructors.items()}
        made_with = {str(one) for one in self.made_with}
        return self.awaited, self.missed, constructors, made_with


class EngineFiles(NamedTuple):
    """What the engine writes and keeps: for each module, None for one it
    cannot read, and for the functions that one file hands to another; and what
    it keeps of those for the next run."""

    files: dict[str, ByCaller | None]
    kept: dict[str, Kept]
    followed: ByCaller
    flows: PythonFlowsHandle


def engine_files(
    linked: PythonLinkedHandle,
    foreign_bases: dict[str, list[str]],
    asked: dict[str, dict[PythonCalledName, str]],
    before: PythonFlowsHandle | None = None,
    strings: StringCallNames | None = None,
) -> EngineFiles:
    files: dict[str, ByCaller | None] = {}
    kept: dict[str, Kept] = {}

    def written(module_qn: str, calls: PythonFileCalls | None) -> None:
        files[module_qn] = None
        if calls is not None:
            files[module_qn] = by_caller(calls.rows)
            kept[module_qn] = Kept(
                calls.awaited, calls.missed, calls.constructors, set(calls.made_with)
            )

    rows, flows = python_engine.python_file_edges(
        linked, foreign_bases, asked, written, strings, before
    )
    return EngineFiles(files, kept, by_caller(rows), flows)


class WrittenFiles(IndexedCalls):
    """An indexed repository, with the edges the call pass wrote for each
    Python file, and for the functions the files hand to one another, and what
    it kept of each file."""

    def __init__(self, repo: Path, scratch: Path) -> None:
        self.files: dict[str, ByCaller] = {}
        self.awaited: dict[str, set[str]] = {}
        self.followed: ByCaller = {}
        self._now: ByCaller | None = None
        self._walked: str | None = None
        super().__init__(repo, scratch, self._record)
        modules = {path: module_qn for module_qn, path in self.paths.items()}
        self.written = {
            modules[repo / path]: edges for path, edges in self.files.items()
        }
        self.kept = {
            modules[repo / path]: self._kept(repo / path, awaited)
            for path, awaited in self.awaited.items()
        }

    def _kept(self, path: Path, awaited: set[str]) -> Kept:
        processor = self.processor
        constructors = {
            class_qn: processor.ctor_class_details(class_qn)[:2]
            for class_qn in processor.ctor_classes_for(path)
        }
        return Kept(
            awaited,
            processor.field_call_names_for(path),
            constructors,
            set(processor.raw_field_sites_for(path)),
        )

    def _record(self, patch: pytest.MonkeyPatch) -> None:
        run = CallProcessor.process_calls_in_file
        follow = CallProcessor.finalize_callable_param_flow
        write = _StatefulIngestor.ensure_relationship_batch
        note = ImportProcessor.note_unresolved

        def noted(imports: ImportProcessor, module_qn: str, name: str) -> None:
            if self._walked is not None and name:
                self.awaited[self._walked].add(name)
            note(imports, module_qn, name)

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
                self._walked = path
                self.awaited[path] = set()
            run(
                processor,
                file_path,
                root_node,
                language,
                queries,
                func_class_captures_cache,
            )
            self._now = self._walked = None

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
        patch.setattr(ImportProcessor, "note_unresolved", noted)

    def engine(self) -> EngineFiles:
        asked: dict[str, dict[PythonCalledName, str]]
        asked = {module_qn: {} for module_qn in self.written}
        return engine_files(self.linked, self.foreign_bases, asked)

    def compared(self, found: EngineFiles) -> Iterator[tuple[str, ByCaller, ByCaller]]:
        """Each module, with what Python and the engine write, and last
        `FOLLOWED`."""
        for module_qn, python in self.written.items():
            engine = found.files[module_qn]
            assert engine is not None, module_qn
            yield module_qn, python, engine
        yield FOLLOWED, self.followed, found.followed


def assert_same_files(read: WrittenFiles) -> Size:
    found = read.engine()
    apart = [
        f"{name} of {module_qn}:\n  only Python {sorted(python - engine, key=str)}"
        f"\n  only the engine {sorted(engine - python, key=str)}"
        for module_qn, kept in read.kept.items()
        for name, python, engine in zip(
            Kept._fields, kept.entries(), found.kept[module_qn].entries(), strict=True
        )
        if python != engine
    ]
    assert not apart, f"{len(apart)} kept apart:\n" + "\n".join(apart[:SHOWN])
    written: list[PythonEdge] = []
    differences: list[str] = []
    for module_qn, python, engine in read.compared(found):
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
    of_file = read.engine().files[module_qn]
    assert of_file is not None
    written = ((name, edge) for (_, name), edges in of_file.items() for edge in edges)
    for name, edge in written:
        caller = name.removeprefix(module_qn).lstrip(cs.SEPARATOR_DOT)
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


def followed_by_label(read: WrittenFiles) -> dict[str, str]:
    """What the engine writes of the functions the files hand to one another,
    on each marked line of any file: the caller, a `>`, what it calls as
    `Corner` writes it, and the parameter it calls it by. What has no line is
    under an empty label, and what is on no marked line under its place."""
    marks = {
        module_qn: MarkedLines(path.read_text(encoding="utf-8")).labels
        for module_qn, path in read.paths.items()
        if path.suffix == cs.EXT_PY
    }
    found: dict[str, set[str]] = {
        label: set() for labels in marks.values() for label in labels.values()
    }
    for (_, caller), edges in read.engine().followed.items():
        module_qn = max(
            (name for name in marks if f"{caller}.".startswith(f"{name}.")), key=len
        )
        for edge in edges:
            text = f"{caller.removeprefix(f'{PROJECT}.')}> {spelled(edge)}"
            if (parameter := edge.properties.get(cs.KEY_VIA_PARAM)) is not None:
                text += f" by {parameter}"
            label = ""
            if (line := edge.properties.get(cs.KEY_LINE)) is not None:
                at = int(str(line)) - 1
                label = marks[module_qn].get(at, f"{module_qn}:{line}")
            found.setdefault(label, set()).add(text)
    return {label: ", ".join(sorted(edges)) for label, edges in found.items()}
