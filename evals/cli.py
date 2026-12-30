from pathlib import Path
from typing import Annotated

import typer
from loguru import logger
from rich.console import Console
from rich.table import Table

from . import constants as ec
from . import logs as ls
from .ast_oracle import extract_oracle_graph
from .cgr_graph import extract_cgr_graph
from .preview import Preview, use_preview
from .score import score
from .structure_report import render, write_outputs
from .types_defs import ScoreResult

_TITLE = "cgr L1 structure eval (Python)"

console = Console()


def evaluate(target: Path, project: str) -> ScoreResult:
    logger.info(ls.EXTRACTING_CGR.format(target=target, project=project))
    cgr_graph = extract_cgr_graph(target, project)
    logger.success(
        ls.CGR_GRAPH_DONE.format(nodes=len(cgr_graph.nodes), edges=len(cgr_graph.edges))
    )

    logger.info(ls.EXTRACTING_ORACLE.format(target=target))
    oracle_graph = extract_oracle_graph(target, project)
    logger.success(
        ls.ORACLE_GRAPH_DONE.format(
            nodes=len(oracle_graph.nodes), edges=len(oracle_graph.edges)
        )
    )
    return score(cgr_graph, oracle_graph)


def main(
    target: Annotated[
        Path, typer.Option(help="Directory to evaluate (cgr repo source).")
    ] = Path(ec.DEFAULT_TARGET),
    project_name: Annotated[
        str, typer.Option(help="cgr project name; defaults to target dir name.")
    ] = "",
    out_dir: Annotated[
        Path, typer.Option(help="Directory for scores.csv and diff.json.")
    ] = Path(ec.DEFAULT_OUT_DIR),
    preview: Preview = "",
) -> None:
    use_preview(preview)
    target = target.resolve()
    result = evaluate(target, project_name or target.name)
    write_outputs(result, out_dir, ec.SCORES_FILENAME, ec.DIFF_FILENAME)
    _render(result)


def _render(result: ScoreResult) -> None:
    render(result, _TITLE)

    loc = result.location
    location_table = Table(title="span (end_line) accuracy on matched defs")
    location_table.add_column("matched", justify="right")
    location_table.add_column("end_exact", justify="right")
    location_table.add_column("end_within_1", justify="right")
    location_table.add_column("mean_abs_delta", justify="right")
    location_table.add_column("max_abs_delta", justify="right")
    location_table.add_row(
        str(loc.matched),
        str(loc.end_exact),
        str(loc.end_within_one),
        f"{loc.mean_abs_delta:.4f}",
        str(loc.max_abs_delta),
    )
    console.print(location_table)


if __name__ == "__main__":
    typer.run(main)
