"""A Rust free function reached through a glob `use` binds exactly.

rustc resolves `use crate::shapes::*;` at compile time, as it does a named
`use`, yet every function call through a glob was labelled `heuristic`, so
`rename` refused it (mdBook's `set_dest_dir`). And a globbed module holding
the function only through its own `pub use self::inner::*;` was not
followed: the call fell to the project-wide name search and bound a
same-named decoy (issue #3172).
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import (
    create_and_run_updater,
    get_relationships,
)

_RUST = {
    "Cargo.toml": '[package]\nname = "rsglob"\nversion = "0.1.0"\nedition = "2021"\n',
    "src/lib.rs": (
        "pub mod app;\npub mod child;\npub mod decoy;\npub mod prelude;\n"
        "pub mod shapes;\npub mod util;\n"
        "use crate::shapes::*;\n"
        "pub fn top_helper() -> u32 { 1 }\n"
        "pub fn via_glob() -> u32 {\n    total() + helper()\n}\n"
        "pub fn via_named() -> u32 { crate::util::build() }\n"
    ),
    "src/shapes/mod.rs": "mod inner;\npub use self::inner::*;\npub fn total() -> u32 { 1 }\n",
    "src/shapes/inner.rs": "pub fn helper() -> u32 { 2 }\n",
    "src/decoy.rs": (
        "pub fn total() -> u32 { 99 }\npub fn helper() -> u32 { 99 }\n"
        "pub fn build() -> u32 { 99 }\npub fn top_helper() -> u32 { 99 }\n"
    ),
    "src/child.rs": "use super::*;\npub fn f() -> u32 { top_helper() }\n",
    "src/util.rs": "pub fn build() -> u32 { 3 }\n",
    "src/prelude.rs": "pub use crate::util::build;\n",
    "src/app.rs": "use crate::prelude::*;\npub fn go() -> u32 { build() }\n",
}


_Calls = dict[tuple[str, str], str]


def _calls(
    root: Path,
    files: dict[str, str],
    grammar: str,
    rel_types: tuple[cs.RelationshipType, ...] = (cs.RelationshipType.CALLS,),
) -> _Calls:
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")
    mock = MagicMock()
    create_and_run_updater(root, mock, skip_if_missing=grammar)
    return {
        (str(c.args[0][2]).split(".", 1)[1], str(c.args[2][2]).split(".", 1)[1]): str(
            (c.kwargs.get("properties") or {}).get(cs.KEY_RESOLUTION)
        )
        for rel_type in rel_types
        for c in get_relationships(mock, rel_type)
    }


@pytest.fixture(scope="module")
def rust(tmp_path_factory: pytest.TempPathFactory) -> _Calls:
    return _calls(tmp_path_factory.mktemp("rs3172") / "rsglob", _RUST, "rust")


def _callees(calls: _Calls, caller: str) -> dict[str, str]:
    return {to: res for (src, to), res in calls.items() if src == caller}


def test_a_glob_imported_function_binds_exactly(rust: _Calls) -> None:
    assert _callees(rust, "src.lib.via_glob") == {
        "src.shapes.total": "exact",
        "src.shapes.inner.helper": "exact",
    }, rust


_RUST_VISIBILITY = {
    "Cargo.toml": '[package]\nname = "rsvis"\nversion = "0.1.0"\nedition = "2021"\n',
    "src/lib.rs": (
        "pub mod api;\npub mod app;\npub mod facade;\npub mod hidden;\n"
        "pub mod pick;\npub mod private_build;\npub mod util;\npub mod visible;\n"
    ),
    # `helper` is private to `hidden`, so `use hidden::*` cannot import it.
    "src/hidden.rs": "fn helper() -> u32 { 99 }\npub fn other() -> u32 { 0 }\n",
    "src/visible.rs": "pub fn helper() -> u32 { 1 }\n",
    "src/pick.rs": (
        "use crate::hidden::*;\nuse crate::visible::*;\n"
        "pub fn go() -> u32 { helper() + other() }\n"
    ),
    # `facade`'s private `use` binds `make` for `facade` alone.
    "src/facade.rs": (
        "use crate::private_build::build as make;\n"
        "pub fn unrelated() -> u32 { make() }\n"
    ),
    "src/api.rs": "pub use crate::util::build as make;\n",
    "src/private_build.rs": "pub fn build() -> u32 { 99 }\n",
    "src/util.rs": "pub fn build() -> u32 { 3 }\n",
    "src/app.rs": (
        "use crate::facade::*;\nuse crate::api::*;\npub fn go() -> u32 { make() }\n"
    ),
}


@pytest.fixture(scope="module")
def rust_visibility(tmp_path_factory: pytest.TempPathFactory) -> _Calls:
    return _calls(
        tmp_path_factory.mktemp("rs3172vis") / "rsvis", _RUST_VISIBILITY, "rust"
    )


def test_two_globs_supplying_a_name_bind_the_one_they_can_see(
    rust_visibility: _Calls,
) -> None:
    # `hidden::helper` is private, so `use crate::hidden::*;` does not import
    # it and rustc takes `visible`'s; `other`, which only `hidden` supplies,
    # is exact too.
    assert _callees(rust_visibility, "src.pick.go") == {
        "src.visible.helper": "exact",
        "src.hidden.other": "exact",
    }, rust_visibility


def test_a_glob_does_not_follow_a_private_use_of_its_base(
    rust_visibility: _Calls,
) -> None:
    # `facade`'s private `use ... as make` is not importable through
    # `facade::*`; `api`'s public re-export is what `make` names.
    assert _callees(rust_visibility, "src.app.go") == {"src.util.build": "exact"}, (
        rust_visibility
    )


_RUST_PRIVATE = {
    "Cargo.toml": '[package]\nname = "rspriv"\nversion = "0.1.0"\nedition = "2021"\n',
    "src/lib.rs": (
        "pub mod hidden;\npub mod shapes;\npub mod user;\nfn secret() -> u32 { 1 }\n"
    ),
    # `drop` is private to `hidden`: a glob outside it does not import it,
    # and `drop(v)` there calls the prelude's. `hidden::below` sees it.
    "src/hidden.rs": (
        "pub mod below;\nfn drop<T>(_value: T) {}\npub fn keep() {}\n"
        "pub(crate) fn shared() {}\n"
    ),
    "src/hidden/below.rs": "use super::*;\npub fn go(v: u32) { keep(); drop(v) }\n",
    "src/user.rs": (
        "use crate::hidden::*;\nuse super::*;\n"
        "pub fn go(v: u32) -> u32 { keep(); shared(); drop(v); secret() }\n"
    ),
    # `inner::child` sees `inner`'s private `drop`, but `shapes` does not,
    # so its `pub use self::inner::*;` does not pass `drop` on.
    "src/shapes/mod.rs": "pub mod inner;\npub use self::inner::*;\n",
    "src/shapes/inner.rs": "pub mod child;\nfn drop<T>(_value: T) {}\n",
    "src/shapes/inner/child.rs": (
        "use crate::shapes::*;\npub fn go(v: u32) { drop(v) }\n"
    ),
}


@pytest.fixture(scope="module")
def rust_private(tmp_path_factory: pytest.TempPathFactory) -> _Calls:
    return _calls(
        tmp_path_factory.mktemp("rs3242priv") / "rspriv", _RUST_PRIVATE, "rust"
    )


def test_a_private_function_outside_the_globbing_module_is_not_exact(
    rust_private: _Calls,
) -> None:
    callees = _callees(rust_private, "src.user.go")
    assert callees.get("src.hidden.keep") == "exact", rust_private
    assert callees.get("src.hidden.shared") == "exact", rust_private
    assert callees.get("src.hidden.drop") != "exact", rust_private


def test_a_private_function_the_glob_can_see_stays_exact(
    rust_private: _Calls,
) -> None:
    # A private item is visible to its module and every module below it, so
    # `use super::*;` imports it, from a crate root's sibling files as well.
    assert _callees(rust_private, "src.user.go").get("src.lib.secret") == "exact"
    assert _callees(rust_private, "src.hidden.below.go") == {
        "src.hidden.keep": "exact",
        "src.hidden.drop": "exact",
    }, rust_private


_RUST_SCOPED = {
    "Cargo.toml": '[package]\nname = "rsscope"\nversion = "0.1.0"\nedition = "2021"\n',
    "src/lib.rs": (
        "pub mod a;\npub mod amb;\npub mod amb_kinds;\npub mod b;\npub mod far;\n"
        "pub mod nest;\npub mod sib;\npub mod t;\n"
    ),
    "src/a.rs": "pub(crate) fn helper() -> u32 { 1 }\npub(crate) fn drop<T>(_value: T) {}\n",
    "src/b.rs": "pub fn helper() -> u32 { 2 }\npub fn Make(x: u32) -> u32 { x }\n",
    # Visible too, though only functions record visibility: also ambiguous.
    "src/t.rs": "pub struct Make(pub u32);\n",
    "src/amb_kinds.rs": "use crate::b::*;\nuse crate::t::*;\npub fn go() { Make(1); }\n",
    "src/sib.rs": "use crate::a::*;\npub fn go() -> u32 { drop(0u32); helper() }\n",
    # Both `helper`s are visible here, so rustc rejects the call as ambiguous.
    "src/amb.rs": "use crate::a::*;\nuse crate::b::*;\npub fn go() -> u32 { helper() }\n",
    "src/nest.rs": "pub mod inner;\npub mod peer;\n",
    "src/nest/inner.rs": (
        "pub(super) fn drop<T>(_value: T) {}\npub(in crate::nest) fn deep() {}\n"
    ),
    "src/nest/peer.rs": "use super::inner::*;\npub fn go(v: u32) { drop(v); deep() }\n",
    "src/far.rs": "use crate::nest::inner::*;\npub fn go(v: u32) { drop(v) }\n",
    # The binary is a crate of its own: the library's `pub(crate)` items are
    # not visible to it, and `drop` is the prelude's.
    "src/main.rs": "use rsscope::a::*;\nfn main() { drop(0u32) }\n",
}


@pytest.fixture(scope="module")
def rust_scoped(tmp_path_factory: pytest.TempPathFactory) -> _Calls:
    return _calls(
        tmp_path_factory.mktemp("rs3242scope") / "rsscope", _RUST_SCOPED, "rust"
    )


_RUST_KINDS = {
    "Cargo.toml": '[package]\nname = "rskinds"\nversion = "0.1.0"\nedition = "2021"\n',
    "src/lib.rs": (
        "#[macro_use]\nmod loud;\npub mod ffi;\npub mod mac;\npub mod shapes;\n"
        "pub mod user;\n"
    ),
    # `loud`'s `shout!` is in scope by text order in every later module.
    "src/loud.rs": "macro_rules! shout {\n    () => {};\n}\n",
    # An `extern` block's declarations take visibility as a fn does.
    "src/ffi.rs": 'extern "C" {\n    fn drop(value: u32);\n    pub fn open(value: u32);\n}\n',
    # `mac`'s `shout!` is no path item of `mac`, so `use crate::mac::*;`
    # does not import it; its own child sees it by text order.
    "src/mac.rs": "macro_rules! shout {\n    () => {};\n}\npub mod kid;\n",
    "src/mac/kid.rs": "use super::*;\npub fn go() { shout!(); }\n",
    "src/shapes.rs": "struct Ok(u32);\n",
    "src/user.rs": (
        "use crate::ffi::*;\nuse crate::mac::*;\nuse crate::shapes::*;\n"
        "pub fn go() {\n    unsafe { open(1) };\n    drop(1u32);\n    shout!();\n"
        "    let _ = Ok::<u32, ()>(1);\n}\n"
    ),
}


@pytest.fixture(scope="module")
def rust_kinds(tmp_path_factory: pytest.TempPathFactory) -> _Calls:
    # A tuple struct's constructor call is an INSTANTIATES edge.
    return _calls(
        tmp_path_factory.mktemp("rs3242kinds") / "rskinds",
        _RUST_KINDS,
        "rust",
        (cs.RelationshipType.CALLS, cs.RelationshipType.INSTANTIATES),
    )


_NAMED_IMPORTS = {
    "Cargo.toml": '[package]\nname = "app"\nversion = "0.1.0"\nedition = "2021"\n',
    "src/lib.rs": """pub mod aaa;
pub mod text;
pub mod util;
pub mod glob;
pub mod user;
pub use text::pad;
pub use util::trim as clean;
pub use text::pad as left_pad;
""",
    "src/text.rs": """pub fn pad(s: &str) -> &str { s }
pub fn trim(s: &str) -> &str { s }
""",
    "src/aaa.rs": """pub fn pad(n: u32) -> u32 { n }
pub fn trim(n: u32) -> u32 { n }
pub fn clean(n: u32) -> u32 { n }
pub fn left_pad(n: u32) -> u32 { n }
""",
    "src/util.rs": "pub use crate::text::trim;\n",
    "src/glob.rs": "pub use crate::text::*;\n",
    "src/user.rs": """use crate::pad;
use crate::util::trim;
use crate::{clean, left_pad};
use crate::glob::trim as strip;
pub fn run() { pad("x"); trim("y"); }
pub fn renamed() { left_pad("x"); }
pub fn chain() { clean("x"); }
pub fn wildcard() { strip("y"); }
""",
}


@pytest.mark.parametrize(
    ("caller", "names"),
    [
        ("run", {"pad", "trim"}),
        ("renamed", {"pad"}),
        ("chain", {"trim"}),
        ("wildcard", {"trim"}),
    ],
)
def test_named_import_follows_the_published_function(
    tmp_path: Path, caller: str, names: set[str]
) -> None:
    calls = _calls(tmp_path / "rsnamed", _NAMED_IMPORTS, "rust")
    assert _callees(calls, f"src.user.{caller}") == {
        f"src.text.{name}": cs.EdgeResolution.EXACT for name in names
    }


def test_named_import_through_globs_skips_private_functions(tmp_path: Path) -> None:
    # Greptile P1, PR #4095: `pub use crate::hidden::*; pub use crate::visible::*;`
    # cannot re-export a private `hidden::helper`, so `use crate::facade::helper`
    # must resolve to `visible::helper` rather than `hidden::helper`.
    files = {
        "Cargo.toml": '[package]\nname = "app"\nversion = "0.1.0"\nedition = "2021"\n',
        "src/lib.rs": "pub mod hidden;\npub mod visible;\npub mod facade;\npub mod user;\n",
        "src/hidden.rs": "fn helper() {}\n",
        "src/visible.rs": "pub fn helper() {}\n",
        "src/facade.rs": "pub use crate::hidden::*;\npub use crate::visible::*;\n",
        "src/user.rs": "use crate::facade::helper;\npub fn run() { helper(); }\n",
    }
    calls = _calls(tmp_path / "rsnamedvis", files, "rust")
    assert _callees(calls, "src.user.run") == {
        "src.visible.helper": cs.EdgeResolution.EXACT
    }


def test_glob_rejection_does_not_poison_sibling_visible_branch(tmp_path: Path) -> None:
    # Greptile P1, PR #4095: an inaccessible glob branch reaching `hidden::helper`
    # via `bad` must not poison cycle tracking for the sibling `super::*` branch
    # inside `hidden` that can legally see `hidden::helper`.
    files = {
        "Cargo.toml": '[package]\nname = "app"\nversion = "0.1.0"\nedition = "2021"\n',
        "src/lib.rs": "pub mod bad;\npub mod hidden;\n",
        "src/bad.rs": "pub use crate::hidden::*;\n",
        "src/hidden.rs": """fn helper() {}
pub mod good {
    use super::*;
    pub mod facade {
        use crate::bad::*;
        use super::*;
        pub mod child {
            pub fn run() {
                super::helper();
            }
        }
    }
}
""",
    }
    calls = _calls(tmp_path / "rsbranchvis", files, "rust")
    assert _callees(calls, "src.hidden.good.facade.child.run") == {
        "src.hidden.helper": cs.EdgeResolution.EXACT
    }


def test_glob_diamond_missing_subtree_stays_linear(tmp_path: Path) -> None:
    # Greptile P1 + CodeRabbit Major, PR #4095: a deep acyclic glob diamond
    # that does not define `helper` must memoize context-independent misses so
    # traversal stays O(V+E) instead of exponential before finding `real::helper`.
    layers = 20
    mod_decls = ["pub mod real;", "pub mod facade;", "pub mod user;"]
    files: dict[str, str] = {
        "Cargo.toml": '[package]\nname = "app"\nversion = "0.1.0"\nedition = "2021"\n',
        "src/real.rs": "pub fn helper() {}\n",
        "src/facade.rs": "pub use crate::l0_a::*;\npub use crate::l0_b::*;\npub use crate::real::*;\n",
        "src/user.rs": (
            "use crate::facade::helper;\n"
            "use crate::facade::missing_fn;\n"
            "pub fn run() { helper(); missing_fn(); }\n"
        ),
    }
    for i in range(layers):
        for side in ("a", "b"):
            name = f"l{i}_{side}"
            mod_decls.append(f"pub mod {name};")
            if i + 1 < layers:
                body = f"pub use crate::l{i + 1}_a::*;\npub use crate::l{i + 1}_b::*;\n"
            else:
                body = "pub fn leaf() {}\n"
            files[f"src/{name}.rs"] = body
    files["src/lib.rs"] = "\n".join(mod_decls) + "\n"
    calls = _calls(tmp_path / "rsdiamond", files, "rust")
    assert _callees(calls, "src.user.run") == {
        "src.real.helper": cs.EdgeResolution.EXACT
    }
