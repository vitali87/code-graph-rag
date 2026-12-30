import pytest

from codebase_rag.parser_loader import load_parsers
from codebase_rag.types_defs import NodeType


def test_ts_annotations_bind_loop_method_calls_end_to_end(tmp_path, mock_ingestor):
    from pathlib import Path

    from codebase_rag.graph_updater import GraphUpdater

    project_path = Path(tmp_path) / "ts_annotation_test"
    project_path.mkdir()
    (project_path / "app.ts").write_text(
        encoding="utf-8",
        data="""
export class Widget {
    render(): string { return "w"; }
}

export class Banner {
    render(): string { return "b"; }
}

export function loadWidgets(): Widget[] {
    return JSON.parse("[]");
}

export class Screen {
    drawDirect(): void {
        for (const w of loadWidgets()) {
            w.render();
        }
    }

    drawStored(): void {
        const widgets: Widget[] = loadWidgets();
        for (const w of widgets) {
            w.render();
        }
    }

    drawOne(): void {
        const single: Widget = JSON.parse("{}");
        single.render();
    }
}
""",
    )

    parsers, queries = load_parsers()
    updater = GraphUpdater(
        ingestor=mock_ingestor,
        repo_path=project_path,
        parsers=parsers,
        queries=queries,
    )
    updater.run()

    project_name = project_path.name
    found = {
        (c[0][0][2], c[0][2][2])
        for c in mock_ingestor.ensure_relationship_batch.call_args_list
        if len(c[0]) >= 3 and c[0][1] == "CALLS" and c[0][2][0] == NodeType.METHOD
    }
    render = f"{project_name}.app.Widget.render"
    decoy = f"{project_name}.app.Banner.render"
    missing = [
        (caller, render)
        for method in ("drawDirect", "drawStored", "drawOne")
        if ((caller := f"{project_name}.app.Screen.{method}"), render) not in found
    ]
    if missing:
        pytest.fail(f"Missing annotation-typed calls: {missing}")
    assert not any(callee == decoy for _caller, callee in found)
