"""A captured parameter remains bound to its lexical declaration but is called by its inner owner."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.language_spec import get_language_for_extension
from codebase_rag.parser_loader import load_parsers


def _calls(root: Path, suffix: str, source: str) -> list[tuple[str, str]]:
    parsers, queries = load_parsers()
    if get_language_for_extension(f".{suffix}") not in parsers:
        pytest.skip(f"Parser unavailable for .{suffix}")
    (root / f"jobs.{suffix}").write_text(source, encoding="utf-8")
    store = MagicMock()
    GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name="proj",
    ).run()
    return sorted(
        (
            call.args[0][2].removeprefix("proj.jobs."),
            call.args[2][2].removeprefix("proj.jobs."),
        )
        for call in store.ensure_relationship_batch.call_args_list
        if call.args[1] == cs.RelationshipType.CALLS
    )


def test_named_closure_owns_forwarded_parameter_call(tmp_path: Path) -> None:
    calls = set(
        _calls(
            tmp_path,
            "ts",
            """
type Render = (value: number) => void;
function install(render: Render) {
    function reload() { render(1); }
    return reload;
}
function forward(render: Render) { return install(render); }
function createRenderer() {
    const render: Render = (value) => {};
    return forward(render);
}
""",
        )
    )
    assert ("install.reload", "createRenderer.render") in calls
    assert ("install", "createRenderer.render") not in calls


def test_shadowed_parameter_not_attributed_to_captured_outer(tmp_path: Path) -> None:
    calls = set(
        _calls(
            tmp_path,
            "ts",
            """
type Render = (value: number) => void;
function other(value: number) {}
function install(render: Render) {
    function reload() { render(1); }
    function shadow(render: Render) { render(2); }
    shadow(other);
    return reload;
}
function createRenderer() {
    const render: Render = (value) => {};
    return install(render);
}
""",
        )
    )
    assert ("install.reload", "createRenderer.render") in calls
    assert ("install.shadow", "other") in calls
    assert ("install.shadow", "createRenderer.render") not in calls
    assert ("install", "createRenderer.render") not in calls


def test_anonymous_callback_retains_existing_attribution(tmp_path: Path) -> None:
    calls = set(
        _calls(
            tmp_path,
            "ts",
            """
type Render = (value: number) => void;
function install(render: Render, values: number[]) {
    values.forEach(v => render(v));
}
function createRenderer() {
    const render: Render = (value) => {};
    install(render, [1]);
}
""",
        )
    )
    assert ("install", "createRenderer.render") in calls


def test_captured_parameter_forwarded_from_named_closure(tmp_path: Path) -> None:
    calls = set(
        _calls(
            tmp_path,
            "ts",
            """
type Render = (value: number) => void;
function install(render: Render) {
    function reload() { render(1); }
    return reload;
}
function forward(render: Render) {
    function create() { return install(render); }
    return create;
}
function createRenderer() {
    const render: Render = (value) => {};
    return forward(render);
}
""",
        )
    )
    assert ("forward.create", "install") in calls
    assert ("install.reload", "createRenderer.render") in calls
    assert ("install", "createRenderer.render") not in calls


def test_shadowed_or_reassigned_capture_not_forwarded(tmp_path: Path) -> None:
    calls = set(
        _calls(
            tmp_path,
            "ts",
            """
type Render = (value: number) => void;
function other(value: number) {}
function install(render: Render) { function reload() { render(1); } return reload; }
function forward(render: Render) {
    function create() { const render = other; return install(render); }
    return create;
}
function mutate(render: Render) {
    function create() { render = other; return install(render); }
    return create;
}
function createRenderer() {
    const render: Render = (value) => {};
    forward(render);
    return mutate(render);
}
""",
        )
    )
    assert ("install.reload", "createRenderer.render") not in calls


# Each body writes a `render` of its own, never the parameter around it.
_WRITES_TO_ANOTHER_BINDING = {
    "parameter": "function unrelated(render: Render) { render = other; }",
    "let": "function unrelated() { let render = other; render = other; }",
    "var": "function unrelated() { var render = other; render = other; }",
    "nested_var": "function unrelated() { if (1) { var render = other; } render = other; }",
    "var_loop": "function unrelated() { for (var render of [other]) { render(1); } }",
    "arrow_parameter": "const unrelated = (render: Render) => { render = other; };",
    "loop": "for (let render = other; ; ) { render = other; }",
    "catch": "try { other(1); } catch (render) { render = other; }",
}


@pytest.mark.parametrize("write", _WRITES_TO_ANOTHER_BINDING)
def test_a_write_to_another_binding_keeps_the_parameter_forwarded(
    write: str, tmp_path: Path
) -> None:
    calls = _calls(
        tmp_path,
        "ts",
        f"""
type Render = (value: number) => void;
function other(value: number) {{}}
function invoke(render: Render) {{ render(1); }}
function forward(render: Render) {{
    {_WRITES_TO_ANOTHER_BINDING[write]}
    invoke(render);
}}
function target(value: number) {{}}
function start() {{ forward(target); }}
""",
    )
    assert ("invoke", "target") in calls


@pytest.mark.parametrize(
    "write",
    [
        "function change() { render = other; }",
        "const change = () => { render = other; };",
        "{ render = other; }",
        "function change() { { let render = other; } render = other; }",
    ],
)
def test_a_write_to_the_parameter_itself_stops_the_forwarding(
    write: str, tmp_path: Path
) -> None:
    calls = _calls(
        tmp_path,
        "ts",
        f"""
type Render = (value: number) => void;
function other(value: number) {{}}
function invoke(render: Render) {{ render(1); }}
function forward(render: Render) {{
    {write}
    invoke(render);
}}
function target(value: number) {{}}
function start() {{ forward(target); }}
""",
    )
    assert ("invoke", "target") not in calls


@pytest.mark.parametrize(
    "shadow",
    [
        "for (const render of others) {{ {inner} }}",
        "for (let render = other; ; ) {{ {inner} }}",
        "try {{ other(1); }} catch (render) {{ {inner} }}",
    ],
)
def test_a_loop_or_catch_binding_is_not_the_captured_parameter(
    shadow: str, tmp_path: Path
) -> None:
    calls = _calls(
        tmp_path,
        "ts",
        f"""
type Render = (value: number) => void;
function other(value: number) {{}}
const others = [other];
function invoke(render: Render) {{ render(1); }}
function forward(render: Render) {{
    {shadow.format(inner="function inner() { invoke(render); }")}
}}
function target(value: number) {{}}
function start() {{ forward(target); }}
""",
    )
    assert ("invoke", "target") not in calls
