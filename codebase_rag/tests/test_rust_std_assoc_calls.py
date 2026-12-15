"""A Rust `Type::f()` whose Type is not a candidate's owner never binds it.

`String::new()`, `Vec::new()`, `Default::default()`, a derived
`Config::default()` or clap's derived `Cli::parse()` name an associated
function of a std/prelude type, or one a derive generates; the graph holds
neither. The qualifier was dropped and the bare name went to the resolver's
guesses, which bound the call to whichever first-party type or module
defined a same-named function (issue #2543: tokio-rs/mini-redis recorded
both binaries' `Cli::parse()` as calls to the RESP parser `Frame::parse`).
"""

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag import constants as cs
from codebase_rag.tests.test_rust_crate_path_trait_linking import (
    _write,
    create_and_run_updater,
)

_FRAME_RS = (
    "pub struct Frame { n: usize }\n\n"
    "impl Frame {\n"
    "    pub fn new() -> Frame { Frame { n: 0 } }\n"
    "    pub fn parse(s: &str) -> Frame { Frame { n: s.len() } }\n"
    "    pub fn from(n: usize) -> Frame { Frame { n } }\n"
    "    pub fn default() -> Frame { Frame { n: 7 } }\n"
    "    pub fn clone(&self) -> Frame { Frame { n: self.n } }\n"
    "}\n"
)


def _index(
    temp_repo: Path, mock_ingestor: MagicMock, name: str, files: dict[str, str]
) -> dict[tuple[str, str], set[str]]:
    project = temp_repo / name
    _write(
        project,
        {"Cargo.toml": f'[package]\nname = "{name}"\nversion = "0.1.0"\n', **files},
    )
    create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")
    edges: dict[tuple[str, str], set[str]] = {}
    for c in mock_ingestor.ensure_relationship_batch.call_args_list:
        if str(c.args[1]) != cs.RelationshipType.CALLS:
            continue
        props = c.kwargs.get("properties") or {}
        edges.setdefault((str(c.args[0][2]), str(c.args[2][2])), set()).add(
            str(props.get(cs.KEY_RESOLUTION))
        )
    return edges


def _callees(edges: dict[tuple[str, str], set[str]], caller: str) -> set[str]:
    return {callee for src, callee in edges if src == caller}


def test_prelude_and_derived_assoc_calls_do_not_bind_project_methods(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # The issue's repro verbatim: app.rs never mentions Frame, yet every
    # line bound one of Frame's same-named methods.
    edges = _index(
        temp_repo,
        mock_ingestor,
        "rs_std_assoc",
        {
            "src/lib.rs": "pub mod frame;\npub mod app;\n",
            "src/frame.rs": _FRAME_RS,
            "src/app.rs": (
                "use std::collections::HashMap;\n\n"
                "#[derive(Default, Debug)]\n"
                "pub struct Config { name: String }\n\n"
                "pub fn build() -> usize {\n"
                "    let s = String::new();\n"
                "    let v: Vec<u8> = Vec::new();\n"
                "    let m: HashMap<u8, u8> = HashMap::new();\n"
                '    let t = String::from("x");\n'
                "    let c = Config::default();\n"
                '    let n: u32 = "42".parse().unwrap();\n'
                "    s.len() + v.len() + m.len() + t.len() + c.name.len() + n as usize\n"
                "}\n"
            ),
        },
    )
    frame = "rs_std_assoc.src.frame.Frame"
    leaked = {
        callee
        for callee in _callees(edges, "rs_std_assoc.src.app.build")
        if callee.startswith(f"{frame}.")
    }
    assert not leaked, edges


def test_std_path_qualified_calls_do_not_bind_project_methods(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # A path through std (written out, or through a `use std::fmt;` head)
    # names std's item; `fmt::Debug::fmt` inside Wrap's own `fmt` must not
    # become a recursion edge onto itself.
    edges = _index(
        temp_repo,
        mock_ingestor,
        "rs_std_path",
        {
            "src/lib.rs": "pub mod frame;\npub mod app;\n",
            "src/frame.rs": _FRAME_RS,
            "src/app.rs": (
                "use std::fmt;\n\n"
                "#[derive(Debug)]\n"
                "pub struct Inner(u8);\n\n"
                "pub struct Wrap(Inner);\n\n"
                "impl fmt::Debug for Wrap {\n"
                "    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {\n"
                "        fmt::Debug::fmt(&self.0, f)\n"
                "    }\n"
                "}\n\n"
                "pub fn build() -> usize {\n"
                "    std::string::String::new().len()\n"
                "}\n"
            ),
        },
    )
    base = "rs_std_path.src"
    assert f"{base}.frame.Frame.new" not in _callees(edges, f"{base}.app.build"), edges
    assert f"{base}.app.Wrap.fmt" not in _callees(edges, f"{base}.app.Wrap.fmt"), edges


def test_external_crate_path_does_not_bind_project_methods(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # mini-redis spells tokio's types by path; the manifest proves `tokio`
    # external, so its `Mutex::new` is no first-party `new`.
    edges = _index(
        temp_repo,
        mock_ingestor,
        "rs_ext_path",
        {
            "Cargo.toml": (
                '[package]\nname = "rs_ext_path"\nversion = "0.1.0"\n\n'
                '[dependencies]\ntokio = "1"\n'
            ),
            "src/lib.rs": "pub mod frame;\npub mod app;\n",
            "src/frame.rs": _FRAME_RS,
            "src/app.rs": (
                "pub fn build() -> u8 {\n"
                "    let m = tokio::sync::Mutex::new(1u8);\n"
                "    m.into_inner()\n"
                "}\n"
            ),
        },
    )
    callees = _callees(edges, "rs_ext_path.src.app.build")
    assert "rs_ext_path.src.frame.Frame.new" not in callees, edges


def test_first_party_assoc_calls_still_resolve_exact(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # The type's own associated fn, by its name, through a `use ... as`
    # alias, and via `Self::` inside its impl.
    edges = _index(
        temp_repo,
        mock_ingestor,
        "rs_own_assoc",
        {
            "src/lib.rs": "pub mod frame;\npub mod app;\n",
            "src/frame.rs": _FRAME_RS
            + (
                "\nimpl Frame {\n"
                "    pub fn empty() -> Frame {\n"
                "        Self::new()\n"
                "    }\n"
                "}\n"
            ),
            "src/app.rs": (
                "use crate::frame::Frame;\n"
                "use crate::frame::Frame as F;\n\n"
                "pub fn build() -> usize {\n"
                "    let a = Frame::new();\n"
                '    let b = F::parse("x");\n'
                "    let _ = (a, b);\n"
                "    1\n"
                "}\n"
            ),
        },
    )
    frame = "rs_own_assoc.src.frame.Frame"
    assert edges.get(("rs_own_assoc.src.app.build", f"{frame}.new")) == {"exact"}
    assert edges.get(("rs_own_assoc.src.app.build", f"{frame}.parse")) == {"exact"}
    assert (f"{frame}.empty", f"{frame}.new") in edges, edges


def test_first_party_type_shadowing_a_prelude_name_resolves_locally(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # A crate's own `String`, defined in the module or imported into it,
    # shadows the prelude's and keeps its exact edge.
    edges = _index(
        temp_repo,
        mock_ingestor,
        "rs_shadow_prelude",
        {
            "src/lib.rs": "pub mod shadow;\npub mod user;\n",
            "src/shadow.rs": (
                "pub struct String { n: usize }\n\n"
                "impl String {\n"
                "    pub fn new() -> String { String { n: 1 } }\n"
                "}\n\n"
                "pub fn make() -> String {\n"
                "    String::new()\n"
                "}\n"
            ),
            "src/user.rs": (
                "use crate::shadow::String;\n\n"
                "pub fn make() -> String {\n"
                "    String::new()\n"
                "}\n"
            ),
        },
    )
    target = "rs_shadow_prelude.src.shadow.String.new"
    assert edges.get(("rs_shadow_prelude.src.shadow.make", target)) == {"exact"}
    assert edges.get(("rs_shadow_prelude.src.user.make", target)) == {"exact"}


def test_std_type_method_from_a_first_party_impl_still_binds(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # `impl From<Foo> for u8` puts a first-party `from` on the std type, so
    # `u8::from(..)` may still reach it; a different type's `from` may not.
    edges = _index(
        temp_repo,
        mock_ingestor,
        "rs_std_impl",
        {
            "src/lib.rs": "pub mod frame;\npub mod conv;\n",
            "src/frame.rs": _FRAME_RS,
            "src/conv.rs": (
                "pub enum Foo { A, B }\n\n"
                "impl From<Foo> for u8 {\n"
                "    fn from(value: Foo) -> Self {\n"
                "        match value {\n"
                "            Foo::A => 0,\n"
                "            Foo::B => 1,\n"
                "        }\n"
                "    }\n"
                "}\n\n"
                "pub fn code() -> u8 {\n"
                "    u8::from(Foo::A)\n"
                "}\n"
            ),
        },
    )
    callees = _callees(edges, "rs_std_impl.src.conv.code")
    assert "rs_std_impl.src.conv.u8.from" in callees, edges
    assert "rs_std_impl.src.frame.Frame.from" not in callees, edges


def test_trait_impl_on_the_prelude_type_still_binds(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # Negative: with no crate `String` at all, a trait impl for the
    # prelude's `String` in another module is what `String::describe()`
    # reaches.
    edges = _index(
        temp_repo,
        mock_ingestor,
        "rs_trait_on_std",
        {
            "src/lib.rs": "pub mod describe;\npub mod app;\n",
            "src/describe.rs": (
                "pub trait Describe {\n"
                "    fn describe() -> usize;\n"
                "}\n\n"
                "impl Describe for String {\n"
                "    fn describe() -> usize { 6 }\n"
                "}\n"
            ),
            "src/app.rs": (
                "use crate::describe::Describe;\n\n"
                "pub fn build() -> usize {\n"
                "    String::describe()\n"
                "}\n"
            ),
        },
    )
    callees = _callees(edges, "rs_trait_on_std.src.app.build")
    assert "rs_trait_on_std.src.describe.String.describe" in callees, edges
