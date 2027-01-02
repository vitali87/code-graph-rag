"""The edges that each caller of an indexed repository writes, on Python's call
pass and on the Rust engine beside it, for the tests that compare the two
(`test_python_engine_edges.py`, `test_python_engine_operators.py`,
`test_python_engine_references.py`)."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import NamedTuple

import pytest
from tree_sitter import Node

from codebase_rag import constants as cs
from codebase_rag import python_engine
from codebase_rag.parsers.call_processor import CallProcessor, _CallScanContext
from codebase_rag.python_engine import PythonEdge, PythonPlacedCall, PythonPlacedCalls
from codebase_rag.tests.js_ts_calls_harness import written_repo
from codebase_rag.tests.python_calls_harness import PROJECT, IndexedCalls, MarkedLines
from codebase_rag.types_defs import LanguageQueries, PropertyDict
from evals.cgr_graph import _StatefulIngestor

SHOWN = 10
_MARKS: dict[str, str] = {
    cs.EdgeResolution.EXACT: "",
    cs.EdgeResolution.OVERLOAD: "+",
    cs.EdgeResolution.HEURISTIC: "?",
}
_KINDS: dict[cs.RelationshipType, str] = {
    cs.RelationshipType.CALLS: "",
    cs.RelationshipType.INSTANTIATES: "new ",
    cs.RelationshipType.REFERENCES: "ref ",
}

type Files = Mapping[str, str]
type Spec = tuple[str, str, str]


class Corner(NamedTuple):
    """Files, and what each marked line of `a.py` writes: the definitions it
    leads to by name, a class whose instance it makes after `new`, one that it
    only refers to after `ref`, each with `?` after it for a guess and `+` for
    one of several."""

    files: Files
    writes: Mapping[str, str]


class _Asking(NamedTuple):
    calls: PythonPlacedCalls
    written: list[PythonEdge]


class Written(IndexedCalls):
    """An indexed repository, with the edges the call pass wrote for each
    caller, apart from those that the engine does not write yet."""

    def __init__(self, repo: Path, scratch: Path) -> None:
        self.asked: dict[str, list[_Asking]] = {}
        self._now: list[PythonEdge] | None = None
        super().__init__(repo, scratch, self._record)

    def _record(self, patch: pytest.MonkeyPatch) -> None:
        enter = CallProcessor._record_python_shadowed_imports
        begin = CallProcessor._ingest_caller_property_reads
        call = CallProcessor._ingest_call_node
        write = _StatefulIngestor.ensure_relationship_batch

        def entered(
            processor: CallProcessor, caller_node: Node, caller_qn: str, module_qn: str
        ) -> None:
            enter(processor, caller_node, caller_qn, module_qn)
            spot = (caller_node.start_byte, caller_node.end_byte, caller_node.type)
            calls = PythonPlacedCalls(caller_qn, None, spot, {}, [])
            self.asked.setdefault(module_qn, []).append(_Asking(calls, []))

        def began(
            processor: CallProcessor,
            caller_node: Node,
            caller_spec: Spec,
            caller_qn: str,
            module_qn: str,
            language: cs.SupportedLanguage,
            queries: Mapping[cs.SupportedLanguage, LanguageQueries],
            class_context: str | None,
            local_var_types: dict[str, str] | None,
        ) -> None:
            if language == cs.SupportedLanguage.PYTHON:
                calls, written = self.asked[module_qn][-1]
                assert calls.caller_qn == caller_qn
                calls = calls._replace(
                    class_context=class_context, local_types=dict(local_var_types or {})
                )
                self.asked[module_qn][-1] = _Asking(calls, written)
                self._now = written
            begin(
                processor,
                caller_node,
                caller_spec,
                caller_qn,
                module_qn,
                language,
                queries,
                class_context,
                local_var_types,
            )

        def called(processor: CallProcessor, ctx: _CallScanContext, node: Node) -> None:
            if ctx.is_python and node.type == cs.TS_PY_CALL:
                spot = PythonPlacedCall(node.start_byte, node.end_byte)
                self.asked[ctx.module_qn][-1].calls.calls.append(spot)
            call(processor, ctx, node)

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
                self._now.append(edge)
            write(ingestor, from_spec, rel_type, to_spec, properties)

        def hide[**P](name: str, run: Callable[P, None]) -> None:
            patch.setattr(CallProcessor, name, self._unseen(run))

        patch.setattr(CallProcessor, "_record_python_shadowed_imports", entered)
        patch.setattr(CallProcessor, "_ingest_caller_property_reads", began)
        patch.setattr(CallProcessor, "_ingest_call_node", called)
        patch.setattr(_StatefulIngestor, "ensure_relationship_batch", wrote)
        # After a caller's last edge none is noted until the next one begins.
        run = self._unseen(CallProcessor._ingest_function_calls, ends=True)
        patch.setattr(CallProcessor, "_ingest_function_calls", run)
        # What a caller's values tell the flow of callbacks.
        hide("_collect_callable_flow", CallProcessor._collect_callable_flow)
        hide("_ingest_callable_param_calls", CallProcessor._ingest_callable_param_calls)

    def _unseen[**P](
        self, run: Callable[P, None], ends: bool = False
    ) -> Callable[P, None]:
        """`run`, whose edges are not noted; with `ends`, whose end is a
        caller's."""

        def unseen(*args: P.args, **kwargs: P.kwargs) -> None:
            written, self._now = self._now, None
            run(*args, **kwargs)
            self._now = None if ends else written

        return unseen

    def engine(self) -> dict[str, list[list[PythonEdge] | None]]:
        return python_engine.python_edges(
            self.linked,
            self.foreign_bases,
            {
                module_qn: [asking.calls for asking in callers]
                for module_qn, callers in self.asked.items()
            },
        )

    def compared(
        self,
    ) -> Iterator[tuple[str, PythonPlacedCalls, list[PythonEdge], list[PythonEdge]]]:
        """Each caller with its module, and what Python and the engine write."""
        found = self.engine()
        for module_qn, callers in self.asked.items():
            for asking, edges in zip(callers, found[module_qn], strict=True):
                assert edges is not None, (module_qn, asking.calls)
                yield module_qn, asking.calls, asking.written, edges


class Size(NamedTuple):
    """How many edges were compared, how many of them make an instance and how
    many only refer to a definition, how many are a guess, and how many lead to
    one of several definitions."""

    edges: int
    instances: int
    references: int
    guesses: int
    several: int


def _typed(edges: list[PythonEdge], rel_type: cs.RelationshipType) -> int:
    return sum(edge.rel_type == rel_type for edge in edges)


def _of(edges: list[PythonEdge], resolution: cs.EdgeResolution) -> int:
    return sum(edge.properties[cs.KEY_RESOLUTION] == resolution for edge in edges)


def by_target(edges: list[PythonEdge]) -> dict[Spec, list[PropertyDict]]:
    """The properties of the edges to each definition, in order: Python writes
    the edges to several definitions in the order of a set."""
    found: dict[Spec, list[PropertyDict]] = {}
    for rel_type, label, target, properties in edges:
        found.setdefault((rel_type, label, target), []).append(properties)
    return found


def assert_same(read: Written) -> Size:
    written: list[PythonEdge] = []
    differences: list[str] = []
    for module_qn, calls, python, engine in read.compared():
        written += python
        if by_target(python) != by_target(engine):
            shown = [edge for edge in python if edge not in engine]
            extra = [edge for edge in engine if edge not in python]
            differences.append(
                f"{calls.caller_qn} in {module_qn}, {len(python)} and {len(engine)}:\n"
                f"  only Python {shown}\n  only the engine {extra}"
            )
    assert not differences, (
        f"{len(differences)} callers write something else on the engine; "
        f"the first {SHOWN}:\n" + "\n".join(differences[:SHOWN])
    )
    return size_of(written)


def size_of(written: list[PythonEdge]) -> Size:
    return Size(
        len(written),
        _typed(written, cs.RelationshipType.INSTANTIATES),
        _typed(written, cs.RelationshipType.REFERENCES),
        _of(written, cs.EdgeResolution.HEURISTIC),
        _of(written, cs.EdgeResolution.OVERLOAD),
    )


def spelled(edge: PythonEdge) -> str:
    """An edge as `Corner` writes it."""
    kind = _KINDS[cs.RelationshipType(edge.rel_type)]
    mark = _MARKS[cs.EdgeResolution(str(edge.properties[cs.KEY_RESOLUTION]))]
    return kind + edge.target.removeprefix(f"{PROJECT}.") + mark


def edges_by_label(read: Written) -> dict[str, list[PythonEdge]]:
    """What the engine writes for each marked line of `a.py`."""
    source = (read.repo / "a.py").read_text(encoding="utf-8")
    labels = MarkedLines(source).labels
    written: dict[str, list[PythonEdge]] = {label: [] for label in labels.values()}
    for module_qn, _, _, engine in read.compared():
        for edge in engine if module_qn == f"{PROJECT}.a" else ():
            line = edge.properties[cs.KEY_LINE]
            if (label := labels.get(int(str(line)) - 1)) is not None:
                written[label].append(edge)
    return written


def assert_corner(corner: Corner, scratch: Path) -> None:
    """Python and the engine write the same, and what the corner says."""
    read = Written(written_repo(scratch / "repo", corner.files), scratch)

    assert_same(read)

    written = {
        label: " ".join(sorted(map(spelled, edges)))
        for label, edges in edges_by_label(read).items()
    }
    assert written == dict(corner.writes)
