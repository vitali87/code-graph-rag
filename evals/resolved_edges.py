"""Compare the indexed graph with independently compiled declaration pairs."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path, PurePosixPath
from typing import Annotated

import typer
from loguru import logger

from codebase_rag import constants as cs
from codebase_rag.parsers.io_access.constants import DYNAMIC_TARGET, ResourceKind

from . import constants as ec
from . import logs as ls
from .cgr_graph import _capture, _CapturingIngestor
from .constants import ResolvedLanguage as Language
from .constants import ResolvedMetric as Metric
from .oracle_guard import oracle_unavailable_exits
from .oracles.resolved import Declaration, ResolvedFacts, run_compiler
from .score import _prf
from .structure_report import render, write_outputs
from .types_defs import DiffBucket, LocationStats, ScoreResult, ScoreRow

type Edge = tuple[str, ...]
type Rows = dict[Metric, set[Edge]]
type Dep = tuple[str, str, bool]
type GraphId = tuple[str, str]
type NamedPosition = tuple[str, int, str]

IMPORT_METRICS = (Metric.IMPORTS, Metric.INTERNAL, Metric.EXTERNAL)
INHERITANCE_METRICS = (Metric.BASES, Metric.SATISFACTION, Metric.OVERRIDES)
_LABELS = frozenset(
    {
        cs.NodeLabel.FUNCTION,
        cs.NodeLabel.METHOD,
        cs.NodeLabel.CLASS,
        cs.NodeLabel.INTERFACE,
        cs.NodeLabel.TYPE,
        cs.NodeLabel.ENUM,
    }
)
_ENV_PREFIX = cs.RESOURCE_QN_FORMAT.format(kind=ResourceKind.ENV, identity="")
_STDOUT = cs.RESOURCE_QN_FORMAT.format(
    kind=ResourceKind.STDOUT, identity=DYNAMIC_TARGET
)
_EMPTY = LocationStats(0, 0, 0, 0.0, 0)


def _imports(language: Language, rows: Rows, deps: Iterable[Dep]) -> None:
    for source, target, external in deps:
        # The TS graph encodes module separators as dots. Preserve the
        # complete specifier, including its subpath, in that spelling.
        if external and language == Language.TYPESCRIPT:
            target = target.replace(cs.SEPARATOR_SLASH, cs.SEPARATOR_DOT)
        metric = Metric.EXTERNAL if external else Metric.INTERNAL
        rows[metric].add((source, target))
        rows[Metric.IMPORTS].add((source, metric.value, target))


def _link(rows: Rows, language: Language, relation: str, left: str, right: str) -> None:
    if relation == cs.RelationshipType.CALLS:
        rows[Metric.CALLS].add((left, right))
    elif relation == cs.RelationshipType.OVERRIDES:
        rows[Metric.OVERRIDES].add((left, right))
    elif language == Language.GO:
        if relation == cs.RelationshipType.IMPLEMENTS:
            rows[Metric.SATISFACTION].add((left, right))
    elif relation in (cs.RelationshipType.INHERITS, cs.RelationshipType.IMPLEMENTS):
        rows[Metric.BASES].add((left, relation, right))


def expected(language: Language, facts: ResolvedFacts) -> Rows:
    rows: Rows = defaultdict(set)
    names = {d.key: d.identity for d in facts.declarations}
    _imports(language, rows, facts.imports)
    for kind, source, target in facts.edges:
        _link(rows, language, kind, names[source], names[target])
    for scope, key in facts.flows:
        rows[Metric.FLOW].add((names[scope], _ENV_PREFIX + key, _STDOUT))
    return rows


def _declarations(
    graph: _CapturingIngestor, facts: ResolvedFacts
) -> dict[GraphId, str]:
    positions: dict[NamedPosition, list[Declaration]] = defaultdict(list)
    for d in facts.declarations:
        positions[d.file, d.line, d.name].append(d)
    candidates: dict[NamedPosition, list[tuple[GraphId, int]]] = defaultdict(list)
    for (label, uid), props in graph.nodes.items():
        if label not in _LABELS:
            continue
        file = str(props.get(cs.KEY_PATH))
        line = props.get(cs.KEY_START_LINE)
        col = props.get(cs.KEY_START_COL)
        if file in facts.files and isinstance(line, int):
            name = str(props.get(cs.KEY_NAME))
            candidates[file, line, name].append(
                ((label, str(uid)), col if isinstance(col, int) else -1)
            )
    ids: dict[GraphId, str] = {}
    for position, nodes in candidates.items():
        targets = positions.get(position, [])
        # A leading modifier can change the start column. A unique name
        # on both sides admits that offset. Same-line twins must match
        # exactly, or a wrong overload would get credit.
        if len(nodes) == len(targets) == 1:
            ids[nodes[0][0]] = targets[0].key
        else:
            for uid, col in nodes:
                for decl in targets:
                    if decl.column == col:
                        ids[uid] = decl.key
    return ids


def _dependencies(
    language: Language, graph: _CapturingIngestor, files: frozenset[str]
) -> set[Dep]:
    modules = {
        str(uid): str(props[cs.KEY_PATH])
        for (label, uid), props in graph.nodes.items()
        if label == cs.NodeLabel.MODULE and cs.KEY_PATH in props
    }
    deps: set[Dep] = set()
    for _, left, rel, label, right in graph.rels:
        if rel != cs.RelationshipType.IMPORTS:
            continue
        source = modules.get(str(left))
        if not source or source not in files:
            continue
        if label == cs.NodeLabel.EXTERNAL_MODULE:
            deps.add((source, str(right), True))
        elif (file := modules.get(str(right))) and file in files:
            # A Go import binds the package as a unit, even when the use
            # that exposed the dependency names a single member.
            target = (
                PurePosixPath(file).parent.as_posix()
                if language == Language.GO
                else file
            )
            deps.add((source, target, False))
    return deps


def observed(
    language: Language, facts: ResolvedFacts, graph: _CapturingIngestor
) -> Rows:
    rows: Rows = defaultdict(set)
    _imports(language, rows, _dependencies(language, graph, facts.files))
    ids = _declarations(graph, facts)
    names = {d.key: d.identity for d in facts.declarations}
    logger.info(ls.RESOLVED_JOIN, matched=len(set(ids.values())), available=len(names))
    for src_label, left, kind, dst_label, right in graph.rels:
        source, target = (
            ids.get((src_label, str(left))),
            ids.get((dst_label, str(right))),
        )
        if source and target:
            _link(rows, language, kind, names[source], names[target])
    scopes = {qn: key for (_, qn), key in ids.items() if key in facts.flow_scopes}
    for qn, src, dst in graph.resource_flows:
        scope = scopes.get(qn)
        if scope and src.startswith(_ENV_PREFIX) and dst == _STDOUT:
            rows[Metric.FLOW].add((names[scope], src, dst))
    return rows


def _display(edges: set[Edge]) -> list[str]:
    return [" -> ".join(edge) for edge in sorted(edges)]


def score(
    language: Language,
    measured: Mapping[Metric, set[Edge]],
    truth: Mapping[Metric, set[Edge]],
    metrics: Iterable[Metric] = tuple(Metric),
) -> ScoreResult:
    rows: list[ScoreRow] = []
    diff: dict[str, DiffBucket] = {}
    for metric in metrics:
        got, want = measured.get(metric, set()), truth.get(metric, set())
        if row := _prf(language.value, metric.value, got, want):
            rows.append(row)
            diff[metric.value] = DiffBucket(
                missing=_display(want - got), extra=_display(got - want)
            )
    return ScoreResult(rows, _EMPTY, diff)


def grade(
    language: Language,
    target: Path,
    project: str,
    out_dir: Path,
    metrics: tuple[Metric, ...],
    scores_file: str,
    diff_file: str,
) -> None:
    with oracle_unavailable_exits():
        facts = run_compiler(target, language)
    graph = _capture(
        target, project, flows=bool(facts.flow_scopes and Metric.FLOW in metrics)
    )
    result = score(
        language, observed(language, facts, graph), expected(language, facts), metrics
    )
    if not result.rows:
        logger.warning(ls.RESOLVED_EMPTY)
    write_outputs(result, out_dir, scores_file, diff_file)
    render(result, ec.RESOLVED_TITLE.format(language=language))


def main(
    language: Annotated[Language, typer.Option(help=ec.RESOLVED_LANGUAGE_HELP)],
    target: Annotated[
        Path,
        typer.Option(
            exists=True, file_okay=False, help="Root of a compilable source project."
        ),
    ],
    project_name: Annotated[
        str, typer.Option(help="Graph project name. Defaults to the target directory.")
    ] = "",
    out_dir: Annotated[
        Path, typer.Option(help="Directory for per-language CSV and JSON differences.")
    ] = Path(ec.DEFAULT_OUT_DIR),
) -> None:
    target = target.resolve()
    stem = ec.RESOLVED_STEM.format(language=language)
    grade(
        language,
        target,
        project_name or target.name,
        out_dir,
        tuple(Metric),
        ec.RESOLVED_SCORES.format(stem=stem),
        ec.RESOLVED_DIFF.format(stem=stem),
    )


if __name__ == "__main__":
    typer.run(main)
