"""Python's evaluations: each takes `--preview`, and together they share one
index of their target and write one table of scores."""

from __future__ import annotations

import csv
import inspect
import json
import re
from collections.abc import Generator
from pathlib import Path
from types import ModuleType

import pytest
import typer
from typer.testing import CliRunner

from codebase_rag import constants as cs
from codebase_rag import index_engine
from evals import (
    cgr_graph,
    cli,
    import_resolution,
    incremental,
    inheritance,
    instantiation,
    jarvis_micro,
    l3,
    module_calls,
    python_suite,
    retrieval,
    static_calls,
)
from evals import constants as ec
from evals.preview import no_preview, use_preview

_ROOT = Path(__file__).resolve().parents[2]
_RECORDED = _ROOT / "fixtures" / "python_evaluations"
_PYTHON = frozenset({cs.SupportedLanguage.PYTHON})
_FILES = {
    "zoo/__init__.py": "",
    "zoo/animal.py": (
        "class Animal:\n    def speak(self):\n        return noise()\n\n\n"
        "def noise():\n    return '...'\n"
    ),
    "zoo/dog.py": (
        "import os\n\nfrom .animal import Animal, noise\n\n\n"
        "class Dog(Animal):\n    def speak(self):\n        return noise()\n\n\n"
        "def walk():\n    return Dog()\n\n\nwalk()\n"
    ),
}


@pytest.fixture
def zoo(tmp_path: Path) -> Path:
    root = tmp_path / "project"
    for name, text in _FILES.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


@pytest.fixture
def preview() -> Generator[None]:
    before = index_engine.PREVIEW
    yield
    index_engine.PREVIEW = before


@pytest.fixture
def indexed(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """The targets indexed, one entry an index."""
    targets: list[Path] = []
    index = cgr_graph._captured_anew

    def counted(
        target: Path, project: str, flows: bool
    ) -> cgr_graph._CapturingIngestor:
        targets.append(target)
        return index(target, project, flows)

    monkeypatch.setattr(cgr_graph, "_captured_anew", counted)
    return targets


def test_the_suite_scores_every_evaluation_from_one_index(
    zoo: Path, tmp_path: Path, indexed: list[Path]
) -> None:
    out = tmp_path / "out"
    result = CliRunner().invoke(
        _app(python_suite),
        ["--target", str(zoo), "--out-dir", str(out), "--probes", "1"],
    )

    assert result.exit_code == 0, result.output
    assert indexed == [zoo]
    with (out / ec.PYTHON_SUITE_SCORES_FILENAME).open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    # All but the trace, which is of cgr itself.
    assert {row[ec.PYTHON_SUITE_EVALUATION] for row in rows} == {
        name.value
        for name in ec.PythonEvaluation
        if name is not ec.PythonEvaluation.TRACE
    }
    wrong = [
        tuple(row.values()) for row in rows if (row["fp"], row["fn"]) != ("0", "0")
    ]
    assert wrong == []
    diff = json.loads((out / ec.PYTHON_SUITE_DIFF_FILENAME).read_text(encoding="utf-8"))
    assert diff.keys() == {row[ec.PYTHON_SUITE_EVALUATION] for row in rows}


def test_a_target_is_indexed_anew_outside_the_suite(
    zoo: Path, indexed: list[Path]
) -> None:
    with cgr_graph.shared_captures():
        shared = [cgr_graph._capture(zoo, "project") for _ in range(2)]
    apart = cgr_graph._capture(zoo, "project")

    assert shared[0] is shared[1]
    assert apart is not shared[0]
    assert indexed == [zoo, zoo]


def _app(module: ModuleType) -> typer.Typer:
    app = typer.Typer()
    app.command()(module.main)
    return app


@pytest.mark.parametrize(
    "module",
    [
        cli,
        import_resolution,
        incremental,
        inheritance,
        instantiation,
        jarvis_micro,
        l3,
        module_calls,
        python_suite,
        retrieval,
        static_calls,
    ],
    ids=lambda module: module.__name__,
)
@pytest.mark.usefixtures("preview")
def test_every_python_evaluation_takes_a_preview(module: ModuleType) -> None:
    assert "preview" in inspect.signature(module.main).parameters
    # Read before anything is indexed or fetched.
    result = CliRunner().invoke(_app(module), ["--preview", "klingon"])
    assert isinstance(result.exception, ValueError)
    assert "klingon" in str(result.exception)


@pytest.mark.usefixtures("preview")
def test_a_preview_can_be_set_aside() -> None:
    use_preview("python")
    with no_preview():
        assert index_engine.PREVIEW == frozenset()
    assert index_engine.PREVIEW == _PYTHON
    use_preview("")
    assert index_engine.PREVIEW == _PYTHON


def test_a_trace_is_scored_by_what_it_finds_in_the_graph() -> None:
    static = {("a", "b"), ("a", "never.traced")}
    traced = {("a", "b"), ("a", "c"), ("a", "C.__init__")}

    result = l3.score_trace(static, traced)

    assert [(row["label"], row["tp"], row["fp"], row["fn"]) for row in result.rows] == [
        (ec.L3_ALL_LABEL, 1, 0, 2),
        (ec.L3_EXPLICIT_LABEL, 1, 0, 1),
    ]
    assert result.diff[ec.L3_DIFF_PREFIX + ec.L3_EXPLICIT_LABEL]["missing"] == [
        "a -> c"
    ]


def test_the_checks_compare_every_recorded_score() -> None:
    workflow = (_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    step = workflow.split("name: Run the Python evaluations", 1)[1].split("- name:")[0]
    named = set(re.findall(r"^\s+score (\S+)", step, re.MULTILINE)) | {"jarvis"}

    recorded = {path.stem for path in _RECORDED.iterdir()}
    assert recorded == named
    assert "same jarvis.json " in step
