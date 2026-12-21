"""A small, hand-labelled definition oracle for every language tier."""

from __future__ import annotations

import shutil
import tempfile
import tomllib
from collections import defaultdict
from pathlib import Path
from typing import Annotated, NamedTuple

import typer
from loguru import logger
from pydantic import BaseModel, Field, PositiveInt, TypeAdapter

from codebase_rag import constants as cs
from codebase_rag.checkout_state import state_dir
from codebase_rag.tools.language_catalog import language_catalog

from . import constants as ec
from . import logs as ls
from .cgr_graph import _capture
from .score import _prf
from .structure_report import render, write_outputs
from .types_defs import DiffBucket, LocationStats, ScoreResult, ScoreRow

_CASES = Path(__file__).with_name(ec.DEFINITION_CASES)


class Definition(NamedTuple):
    kind: str
    name: str
    line: PositiveInt


class Case(BaseModel):
    file: str
    source: str
    expected: set[Definition] = Field(min_length=1)


def installed_cases() -> dict[str, Case]:
    catalog = language_catalog()
    sources = (
        path.read_text(encoding="utf-8")
        for path in sorted(_CASES.glob(ec.DEFINITION_CASE_FILES))
    )
    cases = TypeAdapter(dict[str, Case]).validate_python(
        tomllib.loads("\n".join(sources))
    )
    selected: dict[str, Case] = {}
    for entry in catalog:
        name = entry.name
        if not entry.installed:
            logger.warning(ls.DEFINITION_SKIP, language=name)
            continue
        case = cases.get(name)
        if (
            not case
            or Path(case.file).name != case.file
            or not case.file.endswith(entry.extensions)
        ):
            raise ValueError(ls.DEFINITION_INVALID.format(language=name))
        selected[name] = case
    return selected


def _show(definitions: set[Definition]) -> list[str]:
    return [f"{d.kind} {d.name} @ {d.line}" for d in sorted(definitions)]


def score_definitions() -> ScoreResult:
    cases = installed_cases()
    got: dict[str, set[Definition]] = defaultdict(set)
    rows: list[ScoreRow] = []
    diff: dict[str, DiffBucket] = {}
    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch).resolve()
        owners: dict[str, str] = {}
        for i, (name, case) in enumerate(cases.items()):
            path = root / str(i) / case.file
            path.parent.mkdir()
            path.write_bytes(case.source.encode())
            owners[path.relative_to(root).as_posix()] = name
        try:
            graph = _capture(root, ec.DEFINITION_LABEL)
        finally:
            shutil.rmtree(state_dir(root), ignore_errors=True)
        for (label, _), props in graph.nodes.items():
            owner = owners.get(str(props.get(cs.KEY_PATH)))
            if owner and label in ec.DEFINITION_KINDS:
                line = props.get(cs.KEY_START_LINE)
                got[owner].add(
                    Definition(
                        label,
                        str(props.get(cs.KEY_NAME)),
                        line if isinstance(line, int) else 0,
                    )
                )
    for language, case in cases.items():
        found = got[language]
        if row := _prf(language, ec.DEFINITION_LABEL, found, case.expected):
            rows.append(row)
        diff[language] = DiffBucket(
            missing=_show(case.expected - found), extra=_show(found - case.expected)
        )
    return ScoreResult(rows, LocationStats(0, 0, 0, 0.0, 0), diff)


def main(
    out_dir: Annotated[
        Path,
        typer.Option(
            help="Directory for definition_scores.csv and definition_diff.json."
        ),
    ] = Path(ec.DEFAULT_OUT_DIR),
) -> None:
    result = score_definitions()
    write_outputs(result, out_dir, ec.DEFINITION_SCORES, ec.DEFINITION_DIFF)
    render(result, ec.DEFINITION_TITLE)


if __name__ == "__main__":
    typer.run(main)
