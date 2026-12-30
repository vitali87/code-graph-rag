"""Python's evaluations as one run over one target, its scores in one file.

Each evaluation also runs alone (`python -m evals.static_calls`). Together they
share one index of the target, so that all of them cost about what one does.
The scores of the pinned repositories are kept in `fixtures/python_evaluations`
and CI compares them, line for line: a change that moves a score shows in its
pull request, and the Rust engine has the same numbers to reach (issue #3629,
docs/reports/PHASE4_PYTHON.md, section 7).
"""

import csv
import json
import tempfile
from collections.abc import Callable, Mapping
from functools import partial
from pathlib import Path
from typing import Annotated

import typer
from loguru import logger

from . import (
    cli,
    import_resolution,
    incremental,
    inheritance,
    instantiation,
    l3,
    module_calls,
    retrieval,
    static_calls,
)
from . import constants as ec
from . import logs as ls
from .cgr_graph import shared_captures
from .preview import Preview, use_preview
from .structure_report import render
from .types_defs import ScoreResult

Evaluation = Callable[[Path, str], ScoreResult]
Results = Mapping[ec.PythonEvaluation, ScoreResult]

_ON_ONE_INDEX: Mapping[ec.PythonEvaluation, Evaluation] = {
    ec.PythonEvaluation.STRUCTURE: cli.evaluate,
    ec.PythonEvaluation.MODULE_CALLS: module_calls.evaluate,
    ec.PythonEvaluation.STATIC_CALLS: static_calls.evaluate,
    ec.PythonEvaluation.IMPORTS: import_resolution.evaluate,
    ec.PythonEvaluation.INHERITANCE: inheritance.evaluate,
    ec.PythonEvaluation.INSTANTIATION: instantiation.evaluate,
    # Grep's own scores do not depend on cgr, and need `rg`.
    ec.PythonEvaluation.RETRIEVAL: partial(retrieval.evaluate, grep=False),
}


def run_suite(target: Path, project: str, *, probes: int, trace: bool) -> Results:
    evaluations = dict(_ON_ONE_INDEX)
    with tempfile.TemporaryDirectory(prefix=ec.PYTHON_SUITE_TMP_PREFIX) as scratch:
        if trace:
            evaluations[ec.PythonEvaluation.TRACE] = partial(
                l3.evaluate, workspace=Path(scratch)
            )
        if probes:
            evaluations[ec.PythonEvaluation.INCREMENTAL] = partial(
                incremental.evaluate, sample=probes
            )
        with shared_captures():
            return {
                name: evaluate(target, project)
                for name, evaluate in evaluations.items()
            }


def write_suite(results: Results, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    scores_path = out_dir / ec.PYTHON_SUITE_SCORES_FILENAME
    with scores_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(ec.PYTHON_SUITE_FIELDS), lineterminator="\n"
        )
        writer.writeheader()
        for name, result in results.items():
            for row in result.rows:
                writer.writerow({ec.PYTHON_SUITE_EVALUATION: name.value, **row})
    logger.success(ls.WROTE_SCORES.format(path=scores_path))
    diff_path = out_dir / ec.PYTHON_SUITE_DIFF_FILENAME
    diff_path.write_text(
        json.dumps({name.value: r.diff for name, r in results.items()}, indent=2),
        encoding="utf-8",
    )
    logger.success(ls.WROTE_DIFF.format(path=diff_path))


def main(
    target: Annotated[
        Path, typer.Option(help="Directory of Python sources to evaluate.")
    ] = Path(ec.DEFAULT_TARGET),
    project_name: Annotated[
        str, typer.Option(help="cgr project name; defaults to target dir name.")
    ] = "",
    out_dir: Annotated[
        Path, typer.Option(help="Directory for python_scores.csv and python_diff.json.")
    ] = Path(ec.DEFAULT_OUT_DIR),
    probes: Annotated[int, typer.Option(help=ec.PYTHON_SUITE_HELP_PROBES)] = 0,
    trace: Annotated[
        bool, typer.Option("--trace", help=ec.PYTHON_SUITE_HELP_TRACE)
    ] = False,
    preview: Preview = "",
) -> None:
    use_preview(preview)
    target = target.resolve()
    project = project_name or target.name
    results = run_suite(target, project, probes=probes, trace=trace)
    write_suite(results, out_dir)
    for name, result in results.items():
        render(
            result,
            ec.PYTHON_SUITE_TITLE.format(evaluation=name.value, target=project),
        )


if __name__ == "__main__":
    typer.run(main)
