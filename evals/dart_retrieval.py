"""Grade syntax-only Dart call localization against package:analyzer."""

from pathlib import Path
from typing import Annotated

import typer

from . import constants as ec
from .retrieval_eval import (
    RETRIEVAL_SPECS,
    cgr_call_edges,
    run_retrieval_eval,
    score_retrieval,
)
from .types_defs import CallEdge, CallOracle, ScoreResult

_SPEC = RETRIEVAL_SPECS[ec.RetrievalLanguage.DART]


def oracle_dart_call_edges(target: Path) -> CallOracle:
    return _SPEC.run_oracle(target)


def cgr_dart_call_edges(
    target: Path, project: str, declared: frozenset[str], covered: frozenset[str]
) -> set[CallEdge]:
    return cgr_call_edges(_SPEC, target, project, declared, covered)


def score_dart_retrieval(cgr: set[CallEdge], oracle: set[CallEdge]) -> ScoreResult:
    return score_retrieval(_SPEC, cgr, oracle)


def main(
    target: Annotated[
        Path,
        typer.Option(help="Directory of Dart sources to evaluate call retrieval."),
    ] = Path(ec.LANG_RETRIEVAL_DEFAULT_TARGET),
    project_name: Annotated[
        str,
        typer.Option(help="CGR project name. Defaults to the target directory name."),
    ] = "",
    out_dir: Annotated[
        Path,
        typer.Option(help="Directory for dart_retrieval_scores.csv and diff json."),
    ] = Path(ec.DEFAULT_OUT_DIR),
) -> None:
    run_retrieval_eval(_SPEC, target, project_name, out_dir)


if __name__ == "__main__":
    typer.run(main)
