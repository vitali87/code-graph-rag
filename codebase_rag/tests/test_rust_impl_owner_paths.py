"""Impl blocks name their owner by type path, even across source files (#3170)."""

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag.tests.test_rename_op import _index, _write

FILES = {
    "Cargo.toml": '[package]\nname = "paths"\nversion = "0.1.0"\nedition = "2021"\n',
    "src/ext.rs": """pub struct Plain;
pub struct Wrapper<T>(pub T);
impl Plain { pub fn own(&self) -> u8 { 0 } }
""",
    "src/lib.rs": """pub mod ext;
use std::io;
pub struct Error;
impl From<Error> for io::Error {
    fn from(_: Error) -> Self { io::Error::other("bad") }
}
pub struct Plain;
impl Plain { pub fn local_only(&self) -> u8 { 1 } }
impl ext::Plain { pub fn added(&self) -> u8 { self.own() } }
impl ext::Wrapper<u8> { pub fn get(&self) -> u8 { self.0 } }
impl<T> crate::ext::Wrapper<T> { pub fn inner(&self) -> &T { &self.0 } }
pub fn use_them(p: ext::Plain, w: ext::Wrapper<u8>) -> u8 {
    p.added() + w.get() + *w.inner()
}
""",
}


def test_paths_bind_methods_and_calls_to_the_declaring_type(tmp_path: Path) -> None:
    root = tmp_path / "paths"
    for name, source in FILES.items():
        _write(root, name, source)
    graph = _index(root, MagicMock())
    src = f"{graph.project}.src"
    calls = {(a, b) for a, rel, b, _ in graph.edges if rel == "CALLS"}
    for method in ("Plain.added", "Wrapper.get", "Wrapper.inner"):
        qn = f"{src}.ext.{method}"
        assert graph.nodes[qn]["path"] == "src/lib.rs"
        assert f"{src}.lib.{method}" not in graph.nodes
        assert (f"{src}.lib.use_them", qn) in calls
        assert any(
            a == qn.rpartition(".")[0] and b == qn and rel == "DEFINES_METHOD"
            for a, rel, b, _ in graph.edges
        )
    assert (f"{src}.ext.Plain.added", f"{src}.ext.Plain.own") in calls
    assert f"{src}.lib.Plain.local_only" in graph.nodes
    assert f"{src}.lib.Error.from" not in graph.nodes
    assert f"{src}.lib.std.io.Error.from" in graph.nodes


def test_inline_module_and_use_heads_find_the_same_type(tmp_path: Path) -> None:
    root = tmp_path / "paths"
    for name, source in FILES.items():
        _write(root, name, source)
    _write(
        root,
        "src/lib.rs",
        """pub mod ext;
use crate::ext as foreign;
impl<T> foreign::Wrapper<T> { pub fn first(&self) {} }
impl self::ext::Plain { pub fn second(&self) {} }
mod nested {
    impl super::ext::Plain { pub fn third(&self) {} }
    pub mod local { pub struct Name; }
    impl local::Name { pub fn fourth(&self) {} }
}
""",
    )
    graph = _index(root, MagicMock())
    for method in (
        "ext.Wrapper.first",
        "ext.Plain.second",
        "ext.Plain.third",
        "lib.nested.local.Name.fourth",
    ):
        assert f"{graph.project}.src.{method}" in graph.nodes


def test_same_named_method_on_a_generic_path_is_not_a_self_call(tmp_path: Path) -> None:
    root = tmp_path / "paths"
    _write(root, "Cargo.toml", FILES["Cargo.toml"])
    _write(
        root,
        "src/lib.rs",
        """mod input;
mod window;
use crate::window::WindowContext;
impl input::Processor<u8,u16> { pub fn handle_event(&self, event: u8) {} }
fn windows() -> Vec<WindowContext> { Vec::new() }
fn dispatch() {
    for window_context in windows() {
        window_context.handle_event();
    }
}
""",
    )
    _write(root, "src/input.rs", "pub struct Processor<A,B>(pub A, pub B);")
    _write(
        root,
        "src/window.rs",
        """pub struct WindowContext;
impl WindowContext {
    pub fn handle_event(&self) {
        let processor = crate::input::Processor(0u8,0u16);
        processor.handle_event(42);
    }
}
""",
    )
    graph = _index(root, MagicMock())
    src = f"{graph.project}.src"
    window = f"{src}.window.WindowContext.handle_event"
    processor = f"{src}.input.Processor.handle_event"
    calls = {(a, b) for a, rel, b, _ in graph.edges if rel == "CALLS"}
    assert (window, processor) in calls
    assert (window, window) not in calls
    assert (f"{src}.lib.dispatch", window) in calls


def test_changing_the_impl_file_retires_its_old_methods(tmp_path: Path) -> None:
    from codebase_rag.tests.conftest import force_mtime_after_cache
    from codebase_rag.tests.test_handoff import _embedded_graph, _updater

    root = tmp_path / "paths"
    for name, source in FILES.items():
        _write(root, name, source)
    with _embedded_graph(tmp_path / "graph.sqlite") as graph:

        def methods() -> set[str]:
            return {
                str(row["name"])
                for row in graph.fetch_all("MATCH (m:Method) RETURN m.name AS name")
            }

        _updater(root, graph, state_dir=None, handoff_dir=None).run()
        assert "added" in methods()
        source = FILES["src/lib.rs"]
        for old, new, scoped in (
            ("added", "renamed", False),
            ("renamed", "last", True),
        ):
            source = source.replace(old, new)
            _write(root, "src/lib.rs", source)
            force_mtime_after_cache(root, root / "src/lib.rs")
            updater = _updater(root, graph, state_dir=None, handoff_dir=None)
            if scoped:
                updater.reingest(["src/lib.rs"])
            else:
                updater.run()
            assert old not in methods()
            assert {new, "get", "own", "inner"} <= methods()


def test_method_body_import_keeps_the_impl_source_scope(tmp_path: Path) -> None:
    root = tmp_path / "paths"
    _write(root, "Cargo.toml", FILES["Cargo.toml"])
    _write(root, "src/model.rs", "pub struct Foo;")
    _write(root, "src/helper.rs", "pub fn run() {}")
    _write(
        root,
        "src/lib.rs",
        """mod model;
mod helper;
impl crate::model::Foo {
    pub fn added() {
        use crate::helper::run as invoke;
        invoke();
    }
}
""",
    )
    graph = _index(root, MagicMock())
    src = f"{graph.project}.src"
    calls = {(a, b) for a, rel, b, _ in graph.edges if rel == "CALLS"}
    assert (f"{src}.model.Foo.added", f"{src}.helper.run") in calls
