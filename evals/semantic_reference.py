"""Compare the graph-proximity prototype with cosine on the pinned repositories."""

import csv
import json
from pathlib import Path
from typing import Annotated, NamedTuple

import typer
from rich.console import Console
from rich.table import Table

from codebase_rag import constants as cs
from codebase_rag.tools.graph_rerank import DEFAULT_PROXIMITY_WEIGHT
from scripts.reference_graphs import DEFAULT_CACHE, _git, fetch, load_manifest

from . import constants as ec
from .semantic_search import (
    SemanticCase,
    _rank_of,
    reranked_semantic_ranking,
    score_semantic,
    score_semantic_mrr,
    semantic_inputs,
    semantic_scores,
)

_CASES = Path(__file__).with_name("semantic_cases.json")
_RETAIN = 3 * ec.SEMANTIC_TOP_K
_CONDITIONS = ("Cosine", "Cosine + graph", "Position + graph")
type _Ranking = dict[str, list[str]]


class _Run(NamedTuple):
    project: str
    revision: str
    candidates: int
    cases: list[SemanticCase]
    rankings: tuple[_Ranking, _Ranking, _Ranking]


def _compare(root: Path, project: str, revision: str, answers: dict[str, str]) -> _Run:
    snippets, edges = semantic_inputs(root, project)
    missing = set(answers.values()) - snippets.keys()
    if not answers or missing:
        raise typer.BadParameter(
            f"Expected a nonempty set of indexed answers in {project}. Missing {sorted(missing)}"
        )
    cases = [SemanticCase(query, expected) for query, expected in answers.items()]
    scores = semantic_scores(dict(sorted(snippets.items())), list(answers), _RETAIN)
    baseline = {query: list(hits) for query, hits in scores.items()}
    graph = reranked_semantic_ranking(baseline, edges, cosine_scores=scores)
    positional = reranked_semantic_ranking(baseline, edges)
    return _Run(project, revision, len(snippets), cases, (baseline, graph, positional))


def _write_ranks(path: Path, runs: list[_Run]) -> None:
    with path.open("w", encoding=cs.ENCODING_UTF8, newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("project", "revision", "query", "expected", *_CONDITIONS))
        for run in runs:
            for case in run.cases:
                ranks = [
                    _rank_of(case.expected_qn, ranking[case.query], _RETAIN)
                    for ranking in run.rankings
                ]
                writer.writerow((run.project, run.revision, *case, *ranks))


def _summary(runs: list[_Run]) -> Table:
    k = ec.SEMANTIC_TOP_K
    table = Table(
        title=f"Graph proximity · {_RETAIN} retained · weight {DEFAULT_PROXIMITY_WEIGHT}"
    )
    table.add_column("Condition")
    for label in ("Queries", f"Recall@{k}", f"MRR@{k}", "Reordered"):
        table.add_column(label, justify="right")
    cases = [case for run in runs for case in run.cases]
    for index, condition in enumerate(_CONDITIONS):
        ranking = {q: hits for run in runs for q, hits in run.rankings[index].items()}
        if len(ranking) != len(cases):
            raise typer.BadParameter("Queries must be unique across projects.")
        changed = sum(
            hits != ranking[q] for run in runs for q, hits in run.rankings[0].items()
        )
        recall = score_semantic(cases, ranking, k=k).rows[0][ec.SEMANTIC_RECALL_COLUMN]
        mrr = score_semantic_mrr(cases, ranking, k=k)
        table.add_row(
            condition, str(len(cases)), f"{recall:.4f}", f"{mrr:.4f}", str(changed)
        )
    return table


def main(
    project: Annotated[
        str | None, typer.Option(help="Limit to one labelled project.")
    ] = None,
    cache: Annotated[
        Path, typer.Option(help="Reference checkout cache.")
    ] = DEFAULT_CACHE,
    ranks: Annotated[
        Path | None, typer.Option(help="Save per-query ranks as CSV.")
    ] = None,
) -> None:
    """Compare the same nine candidates per query across pinned projects."""
    labels: dict[str, dict[str, str]] = json.loads(
        _CASES.read_text(encoding=cs.ENCODING_UTF8)
    )
    if project is not None and project not in labels:
        raise typer.BadParameter(f"Choose one of {', '.join(labels)}.")
    manifest = {repo["name"]: repo for repo in load_manifest()}
    console = Console()
    runs: list[_Run] = []
    for name, answers in labels.items():
        if project is not None and project != name:
            continue
        repo = manifest[name]
        root = fetch(repo, cache)
        if _git(["rev-parse", "HEAD"], root) != repo["commit"] or _git(
            ["status", "--porcelain"], root
        ):
            raise typer.BadParameter(
                f"Expected an unmodified checkout at {repo['commit']} in {root}."
            )
        run = _compare(root, name, repo["commit"], answers)
        runs.append(run)
        console.print(f"{name}  {run.candidates} candidates  {len(run.cases)} queries")
    console.print(_summary(runs))
    if ranks:
        _write_ranks(ranks, runs)


if __name__ == "__main__":
    typer.run(main)
