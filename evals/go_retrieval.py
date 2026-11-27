# Multi-language retrieval (Go). File-level call-localization: for each
# first-party Go symbol, which files call it. cgr's Go CALLS edges (caller file
# plus callee simple name) are graded against go/ast call sites over the same
# first-party name universe. Go's own parser is independent of cgr's tree-sitter
# frontend, so this measures cgr's cross-file Go call resolution against ground
# truth.
from pathlib import Path
from typing import Annotated

import typer

from codebase_rag import index_engine

from . import constants as ec
from .retrieval_eval import (
    RETRIEVAL_SPECS,
    cgr_call_edges,
    run_retrieval_eval,
    score_retrieval,
)
from .types_defs import CallEdge, ScoreResult

_SPEC = RETRIEVAL_SPECS[ec.RetrievalLanguage.GO]


def oracle_go_call_edges(target: Path) -> tuple[set[CallEdge], frozenset[str]]:
    oracle = _SPEC.run_oracle(target)
    return oracle.edges, oracle.declared


def cgr_go_call_edges(
    target: Path, project: str, declared: frozenset[str]
) -> set[CallEdge]:
    return cgr_call_edges(_SPEC, target, project, declared)


def score_go_retrieval(cgr: set[CallEdge], oracle: set[CallEdge]) -> ScoreResult:
    return score_retrieval(_SPEC, cgr, oracle)


def main(
    target: Annotated[
        Path, typer.Option(help="Directory of Go sources to evaluate call retrieval.")
    ] = Path(ec.LANG_RETRIEVAL_DEFAULT_TARGET),
    project_name: Annotated[
        str, typer.Option(help="cgr project name; defaults to target dir name.")
    ] = "",
    out_dir: Annotated[
        Path, typer.Option(help="Directory for go_retrieval_scores.csv and diff json.")
    ] = Path(ec.DEFAULT_OUT_DIR),
    preview: Annotated[str, typer.Option(help=ec.PREVIEW_HELP)] = "",
) -> None:
    if preview:
        index_engine.PREVIEW = index_engine.parse_preview(preview)
    run_retrieval_eval(_SPEC, target, project_name, out_dir)


if __name__ == "__main__":
    typer.run(main)
