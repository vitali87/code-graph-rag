from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.import_processor import ImportProcessor
from codebase_rag.parsers.js_ts.type_inference import JsTypeInferenceEngine
from codebase_rag.types_defs import NodeType


@pytest.fixture(scope="module")
def js_parser():
    parsers, _ = load_parsers()
    if cs.SupportedLanguage.JS not in parsers:
        pytest.skip("JavaScript parser not available")
    return parsers[cs.SupportedLanguage.JS]


@pytest.fixture(scope="module")
def ts_parser():
    parsers, _ = load_parsers()
    if cs.SupportedLanguage.TS not in parsers:
        pytest.skip("TypeScript parser not available")
    return parsers[cs.SupportedLanguage.TS]


@pytest.fixture
def mock_import_processor() -> MagicMock:
    processor = MagicMock(spec=ImportProcessor)
    processor.import_mapping = {}
    return processor


@pytest.fixture
def mock_function_registry() -> MagicMock:
    registry = MagicMock()
    registry.__contains__ = MagicMock(return_value=False)
    registry.__getitem__ = MagicMock(return_value=None)
    return registry


@pytest.fixture
def mock_find_method_ast_node() -> MagicMock:
    return MagicMock(return_value=None)


@pytest.fixture
def js_type_engine(
    mock_import_processor: MagicMock,
    mock_function_registry: MagicMock,
    mock_find_method_ast_node: MagicMock,
) -> JsTypeInferenceEngine:
    return JsTypeInferenceEngine(
        import_processor=mock_import_processor,
        function_registry=mock_function_registry,
        project_name="test_project",
        find_method_ast_node_func=mock_find_method_ast_node,
    )


class TestTsAnnotationAndForOfTypes:
    def test_ts_annotations_type_variables_and_arrays(
        self, ts_parser, js_type_engine: JsTypeInferenceEngine
    ) -> None:
        cases = [
            (b"const u: User = fetchOne();", "u", "User"),
            (b"const users: User[] = fetchAll();", "users", "list[User]"),
            (b"const users: Array<User> = fetchAll();", "users", "list[User]"),
            (b"const u: User | null = fetchOne();", "u", "User"),
            (b"let u: User;", "u", "User"),
        ]
        for code, var, expected in cases:
            tree = ts_parser.parse(code)
            result = js_type_engine.build_local_variable_type_map(
                tree.root_node, "myapp.main", cs.SupportedLanguage.TS
            )
            assert result[var] == expected, code

    def test_for_of_and_for_in_element_typing(
        self, js_parser, ts_parser, js_type_engine: JsTypeInferenceEngine
    ) -> None:
        ts_for_of = ts_parser.parse(
            b"const users: User[] = fetchAll();\nfor (const u of users) { u.save(); }\n"
        )
        assert (
            js_type_engine.build_local_variable_type_map(
                ts_for_of.root_node, "myapp.main", cs.SupportedLanguage.TS
            )["u"]
            == "User"
        )

        ts_for_in = ts_parser.parse(
            b"const users: User[] = fetchAll();\nfor (const k in users) { log(k); }\n"
        )
        assert "k" not in js_type_engine.build_local_variable_type_map(
            ts_for_in.root_node, "myapp.main", cs.SupportedLanguage.TS
        )

        js_lit = js_parser.parse(
            b"for (const w of [new Widget(), new Widget()]) { w.render(); }\n"
        )
        assert (
            js_type_engine.build_local_variable_type_map(
                js_lit.root_node, "myapp.main"
            )["w"]
            == "Widget"
        )


def test_ts_annotations_bind_loop_method_calls_end_to_end(tmp_path, mock_ingestor):
    from pathlib import Path

    from codebase_rag.graph_updater import GraphUpdater
    from codebase_rag.parser_loader import load_parsers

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


class TestForOfConservativeCeilings:
    def test_shadowed_and_same_type_for_of_bindings(
        self, ts_parser, js_type_engine: JsTypeInferenceEngine
    ) -> None:
        conflict = ts_parser.parse(
            b"const banners: Banner[] = fetchBanners();\n"
            b"const item: Widget = fetchOne();\n"
            b"for (const item of banners) { item.show(); }\n"
        )
        assert "item" not in js_type_engine.build_local_variable_type_map(
            conflict.root_node, "myapp.main", cs.SupportedLanguage.TS
        )

        untypable = ts_parser.parse(
            b"const item: Widget = fetchOne();\n"
            b"for (const item of banners) { item.show(); }\n"
        )
        assert "item" not in js_type_engine.build_local_variable_type_map(
            untypable.root_node, "myapp.main", cs.SupportedLanguage.TS
        )

        same = ts_parser.parse(
            b"const w: Widget = fetchOne();\n"
            b"const widgets: Widget[] = fetchAll();\n"
            b"for (const w of widgets) { w.render(); }\n"
        )
        assert (
            js_type_engine.build_local_variable_type_map(
                same.root_node, "myapp.main", cs.SupportedLanguage.TS
            )["w"]
            == "Widget"
        )

    def test_heterogeneous_array_and_ambiguous_functions_yield_nothing(
        self, js_parser, ts_parser, js_type_engine: JsTypeInferenceEngine
    ) -> None:
        for code in (
            b"for (const x of [new Widget(), new Banner()]) { x.render(); }\n",
            b"for (const x of [new Widget(), fallback]) { x.render(); }\n",
        ):
            tree = js_parser.parse(code)
            assert "x" not in js_type_engine.build_local_variable_type_map(
                tree.root_node, "myapp.main"
            )

        ambiguous = ts_parser.parse(
            b'function load(): Banner[] { return JSON.parse("[]"); }\n'
            b"function screen(): void {\n"
            b'    const load = (): Widget[] => JSON.parse("[]");\n'
            b"    for (const x of load()) { x.render(); }\n"
            b"}\n"
        )
        assert "x" not in js_type_engine.build_local_variable_type_map(
            ambiguous.root_node, "myapp.main", cs.SupportedLanguage.TS
        )
