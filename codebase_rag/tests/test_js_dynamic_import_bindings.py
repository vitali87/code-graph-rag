"""Literal JS and TS imports bind to the declaration visible at the call (#3161)."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag.tests.test_rename_op import RecordedGraph, _index, _write


def _graph(tmp_path: Path, ext: str, source: str) -> RecordedGraph:
    root = tmp_path / "project"
    for name in ("aaa", "charts"):
        _write(
            root,
            f"{name}.{ext}",
            """export function renderChart(){return 3}
export class Chart {draw(){return 1}}
""",
        )
    _write(
        root,
        f"barrel.{ext}",
        'export * as charts from "./charts.js";\nexport {renderChart as render} from "./charts.js";',
    )
    _write(root, f"app.{ext}", source)
    return _index(root, MagicMock())


@pytest.mark.parametrize("ext", ["ts", "js"])
def test_literal_import_bindings_are_site_local(tmp_path: Path, ext: str) -> None:
    graph = _graph(
        tmp_path,
        ext,
        """import {charts} from "./barrel.js";
export function direct(){return charts.renderChart()}
export async function lazy(){const m = await import("./charts"); return m.renderChart()}
export async function named(){const {renderChart} = await import("./charts"); return renderChart()}
export async function alias(){const {render: draw} = await import("./barrel"); return draw()}
export async function typed(){const {Chart} = await import("./charts"); return new Chart().draw()}
export function deferred(){return import("./charts").then((m)=>m.renderChart())}
export async function other(){const m = await import("./aaa"); return m.renderChart()}
""",
    )
    calls = {
        (
            a.removeprefix(graph.project + "."),
            b.removeprefix(graph.project + "."),
            p["resolution"],
        )
        for a, rel, b, p in graph.edges
        if rel in ("CALLS", "INSTANTIATES")
    }
    for name in ("direct", "lazy", "named", "alias"):
        assert ("app." + name, "charts.renderChart", "exact") in calls, calls
    assert ("app.typed", "charts.Chart", "exact") in calls, calls
    assert ("app.typed", "charts.Chart.draw", "exact") in calls, calls
    assert ("app.other", "aaa.renderChart", "exact") in calls, calls
    assert any(
        a.startswith("app.deferred") and b == "charts.renderChart" and r == "exact"
        for a, b, r in calls
    ), calls
    assert not any(a != "app.other" and b.startswith("aaa.") for a, b, _ in calls)
    assert {
        p["line"]
        for a, rel, b, p in graph.edges
        if rel == "IMPORTS" and a.endswith(".app") and b.endswith(".charts")
    } == {3, 4, 6, 7}


def test_expression_imports_and_shadowing(tmp_path: Path) -> None:
    graph = _graph(
        tmp_path,
        "ts",
        """const Page = React.lazy(() => import("./charts"))
export async function example(x: string){
    const m=await import("./charts");
    function inner(m: any){m.renderChart()}
    await import(x)
    return m.renderChart()
}
""",
    )
    assert {
        p["line"]
        for a, rel, _, p in graph.edges
        if rel == "IMPORTS" and a.endswith(".app")
    } == {1, 3}
    assert any(
        a.endswith(".app")
        and b.endswith(".charts")
        and rel == "IMPORTS"
        and p["line"] == 1
        for a, rel, b, p in graph.edges
    )
    assert not any(
        a.endswith(".inner") and b.endswith(".charts.renderChart")
        for a, _, b, p in graph.edges
    )


def test_dynamic_specifier_does_not_guess_an_unrelated_export(tmp_path: Path) -> None:
    graph = _graph(
        tmp_path,
        "js",
        """async function load(path) {
    const {renderChart} = await import(path)
    return renderChart(() => 1)
}
""",
    )
    assert not any(
        a.endswith(".app.load") and b.endswith(".renderChart")
        for a, _, b, _ in graph.edges
    )
    assert any(
        a.endswith(".app.load") and ".anonymous_" in b for a, _, b, _ in graph.edges
    )
