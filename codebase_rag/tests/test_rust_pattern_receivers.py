"""Scoped receiver types for Rust iteration and payload extraction (#3156)."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag.tests.test_rust_crate_path_trait_linking import (
    _calls,
    _write,
    create_and_run_updater,
)

_TYPES = """
pub struct Widget;
impl Widget { pub fn render(&self) -> u32 { 1 } }
pub struct Other;
impl Other { pub fn render(&self) -> u32 { 2 } }
"""


def _render_calls(
    temp_repo: Path, mock_ingestor: MagicMock, source: str
) -> set[tuple[str, str]]:
    project = temp_repo / "patterns"
    _write(
        project,
        {
            "Cargo.toml": '[package]\nname="patterns"\nversion="0.1.0"\nedition="2021"\n',
            "src/lib.rs": _TYPES + source,
        },
    )
    create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")
    return {
        (
            caller.removeprefix("patterns.src.lib."),
            target.removeprefix("patterns.src.lib."),
        )
        for caller, target in _calls(mock_ingestor)
        if target.endswith(".render")
    }


@pytest.mark.parametrize(
    "source",
    [
        "pub fn draw(ws: Vec<Widget>) { for w in ws { w.render(); } }",
        "pub fn draw(ws: &Vec<Widget>) { for w in ws { w.render(); } }",
        "pub fn draw(ws: &[Widget]) { for w in ws { w.render(); } }",
        "pub fn draw(ws: [Widget; 2]) { for w in &ws { w.render(); } }",
        "pub fn draw(ws: Vec<Widget>) { for w in ws.iter() { w.render(); } }",
        "pub fn draw() { let mut ws: Vec<Widget> = vec![Widget]; for w in ws.iter_mut() { w.render(); } }",
        "pub fn draw(ws: Vec<Widget>) { for w in ws.into_iter() { w.render(); } }",
        "pub fn draw(o: Option<Widget>) { if let Some(ref w) = o { w.render(); } }",
        "pub fn draw(r: Result<Widget, String>) { if let Ok(w) = r { w.render(); } }",
        "pub fn draw(mut it: std::vec::IntoIter<Widget>) { while let Some(w) = it.next() { w.render(); } }",
        "pub fn draw(ws: Vec<Widget>) { let mut it = ws.iter(); while let Some(w) = it.next() { w.render(); } }",
        "pub fn draw(o: Option<Widget>) -> u32 { match o { Some(w) => w.render(), _ => 0 } }",
        "pub fn draw(r: Result<Widget, String>) -> Result<u32, String> { let w = r?; Ok(w.render()) }",
        "pub fn draw(o: Option<Widget>) -> u32 { o.unwrap().render() }",
        'pub fn draw(o: Option<Widget>) { let w = o.expect("widget"); w.render(); }',
    ],
)
def test_element_or_payload_wins_over_decoy(
    temp_repo: Path, mock_ingestor: MagicMock, source: str
) -> None:
    assert _render_calls(temp_repo, mock_ingestor, source) == {
        ("draw", "Widget.render")
    }


def test_field_and_loop_scope(temp_repo: Path, mock_ingestor: MagicMock) -> None:
    calls = _render_calls(
        temp_repo,
        mock_ingestor,
        """
pub struct Screen { widgets: Vec<Widget> }
impl Screen {
    pub fn draw(&self, w: Other) {
        for w in &self.widgets { w.render(); }
        w.render();
    }
}
""",
    )
    assert calls == {("Screen.draw", "Widget.render"), ("Screen.draw", "Other.render")}


def test_unknown_element_does_not_inherit_shadowed_receiver(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    calls = _render_calls(
        temp_repo,
        mock_ingestor,
        """
pub fn draw(w: Other, ws: Vec<String>) {
    for w in &ws { w.render(); }
}
""",
    )
    assert not calls


def test_nested_fields_and_separate_arms(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    calls = _render_calls(
        temp_repo,
        mock_ingestor,
        """
pub struct Data { items: Vec<Widget> }
pub struct Screen { data: std::sync::Arc<Data> }
impl Screen {
    pub fn draw(&self) {
        for w in self.data.items.iter().rev() { w.render(); }
    }
}
pub fn choose(w: Other, o: Result<Widget, String>) -> u32 {
    match o { Ok(w) => w.render(), Err(_) => w.render() }
}
""",
    )
    assert calls == {
        ("Screen.draw", "Widget.render"),
        ("choose", "Widget.render"),
        ("choose", "Other.render"),
    }


def test_iterator_item_and_local_option(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    calls = _render_calls(
        temp_repo,
        mock_ingestor,
        """
pub fn fill(mut it: impl Iterator<Item=Widget>) {
    while let Some(w) = it.next() { w.render(); }
}
pub fn draw() {
    let o: Option<Widget> = Some(Widget);
    if let Some(w) = o { w.render(); }
}
""",
    )
    assert calls == {("fill", "Widget.render"), ("draw", "Widget.render")}


def test_external_element_keeps_module_path(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    calls = _render_calls(
        temp_repo,
        mock_ingestor,
        """
pub fn draw(ws: &[external::Widget]) { for w in ws { w.render(); } }
""",
    )
    assert not calls


def test_iteration_over_local_factory(tmp_path: Path, mock_ingestor: MagicMock) -> None:
    calls = _render_calls(
        tmp_path,
        mock_ingestor,
        """
fn widgets() -> Vec<Widget> { vec![Widget] }
pub fn draw() { for w in widgets() { w.render(); } }
""",
    )
    assert calls == {("draw", "Widget.render")}


def test_inner_let_shadows_loop_binding(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    # Greptile P1, PR #4134: an inner `let w: Other = Other;` (or call-inferred
    # `let w = make_other();`) inside a loop must shadow the loop variable `w`.
    calls = _render_calls(
        tmp_path,
        mock_ingestor,
        """
fn make_other() -> Other { Other }
pub fn draw_typed(ws: Vec<Widget>) {
    for w in ws {
        let w: Other = Other;
        w.render();
    }
}
pub fn draw_inferred(ws: Vec<Widget>) {
    for w in ws {
        let w = make_other();
        w.render();
    }
}
pub fn draw_nested_block(ws: Vec<Widget>) {
    for w in ws {
        {
            let w: Other = Other;
            w.render();
        }
        w.render();
    }
}
""",
    )
    assert ("draw_typed", "Other.render") in calls
    assert ("draw_typed", "Widget.render") not in calls
    assert ("draw_inferred", "Other.render") in calls
    assert ("draw_inferred", "Widget.render") not in calls
    assert ("draw_nested_block", "Other.render") in calls
    assert ("draw_nested_block", "Widget.render") in calls


def test_aliased_module_element_path_resolves_through_imports(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    # Greptile P1, PR #4134: `use crate::models as m;` + `Vec<m::Widget>` must
    # expand `m` through caller imports rather than treating `m::Widget` as external.
    project = tmp_path / "patterns_alias"
    _write(
        project,
        {
            "Cargo.toml": '[package]\nname="patterns_alias"\nversion="0.1.0"\nedition="2021"\n',
            "src/models.rs": "pub struct Widget;\nimpl Widget { pub fn render(&self) -> u32 { 1 } }\n",
            "src/lib.rs": (
                "mod models;\n"
                "use crate::models as m;\n"
                "pub fn draw(ws: Vec<m::Widget>) { for w in ws { w.render(); } }\n"
            ),
        },
    )
    create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")
    calls = {
        (caller, target)
        for caller, target in _calls(mock_ingestor)
        if target.endswith(".render")
    }
    assert (
        "patterns_alias.src.lib.draw",
        "patterns_alias.src.models.Widget.render",
    ) in calls


def test_inner_function_shadows_module_factory(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    # Greptile P1, PR #4134: a nested `fn widgets() -> Vec<Other>` inside `draw`
    # shadows the module-level `fn widgets() -> Vec<Widget>`.
    calls = _render_calls(
        tmp_path,
        mock_ingestor,
        """
fn widgets() -> Vec<Widget> { vec![Widget] }
pub fn draw() {
    fn widgets() -> Vec<Other> { vec![Other] }
    for w in widgets() {
        w.render();
    }
}
""",
    )
    assert ("draw", "Other.render") in calls
    assert ("draw", "Widget.render") not in calls


def test_shadowed_wrapper_invalidates_older_payload_and_element_entries(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    # Codex P2 & CodeRabbit Major, PR #4134: shadowing a wrapper or collection
    # parameter with a local binding must replace or invalidate the older
    # payloads/elements entry within the local's scope while preserving it
    # outside nested blocks.
    calls = _render_calls(
        tmp_path,
        mock_ingestor,
        """
fn unknown_vec() -> Vec<Other> { vec![Other] }

pub fn unwrap_shadowed(o: Option<Widget>) {
    let o = Some(Other);
    let w: Other = o.unwrap();
    w.render();
}

pub fn rebind_vec(w: Other, ws: Vec<Widget>, ys: Vec<Other>) {
    let ws = ys;
    for w in ws {
        w.render();
    }
}

pub fn unknown_shadow_preserves_outer(o: Option<Widget>) {
    {
        let o = Some(Other);
        if let Some(inner_w) = o {
            let _: Other = inner_w;
        }
    }
    if let Some(outer_w) = o {
        outer_w.render();
    }
}

pub fn shadow_option_inside_block(o: Option<Widget>) {
    let o = Some(Other);
    if let Some(w) = o {
        w.render();
    }
}
""",
    )
    assert ("unwrap_shadowed", "Other.render") in calls
    assert ("unwrap_shadowed", "Widget.render") not in calls
    assert ("rebind_vec", "Other.render") in calls
    assert ("rebind_vec", "Widget.render") not in calls
    assert ("unknown_shadow_preserves_outer", "Widget.render") in calls
    assert ("shadow_option_inside_block", "Widget.render") not in calls


def test_closure_parameter_shadows_enclosing_loop_binding(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    calls = _render_calls(
        tmp_path,
        mock_ingestor,
        """
pub fn shadowed_only(ws: Vec<Widget>) {
    for w in ws {
        [Other].iter().for_each(|w| { w.render(); });
    }
}

pub fn shadowed_then_outer(ws: Vec<Widget>, others: Vec<Other>) {
    for w in ws {
        others.iter().for_each(|w| { w.render(); });
        w.render();
    }
}
""",
    )
    assert ("shadowed_only", "Widget.render") not in calls
    assert ("shadowed_then_outer", "Other.render") in calls
    assert ("shadowed_then_outer", "Widget.render") in calls
