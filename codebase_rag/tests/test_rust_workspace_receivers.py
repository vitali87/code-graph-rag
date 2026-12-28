"""A workspace receiver keeps its path through fields and re-exports (#2941)."""

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag.tests.test_rename_op import _index, _write


def _workspace(
    root: Path, app: str, *, facade_prefix: str = ""
) -> set[tuple[str, str, str]]:
    _write(root, "Cargo.toml", '[workspace]\nmembers = ["*"]\nresolver = "2"\n')
    for folder, name, deps in (
        ("real", "lib-walk", ""),
        ("other", "other", ""),
        (
            "facade",
            "facade",
            'lib-walk = { path = "../real" }\nother = { path = "../other" }',
        ),
        (
            "app",
            "app",
            'lib-walk = { path = "../real" }\nfacade = { path = "../facade" }',
        ),
    ):
        _write(
            root,
            f"{folder}/Cargo.toml",
            f'[package]\nname="{name}"\nversion="0.1.0"\nedition="2021"\n[dependencies]\n{deps}\n',
        )
    entry = """pub struct Entry;
impl Entry {
    pub fn new() -> Self { Entry }
    pub fn next(&self) -> &Entry { self }
    pub fn path(&self) -> u32 { 1 }
}
"""
    _write(root, "real/src/lib.rs", "mod walk;\npub use crate::walk::Entry;\n")
    _write(root, "real/src/walk.rs", entry)
    _write(root, "real/examples/example.rs", entry + "fn main() {}\n")
    _write(root, "other/src/lib.rs", entry)
    _write(root, "other/tests/utils.rs", entry.replace("Entry", "TestOnly"))
    _write(
        root,
        "facade/src/lib.rs",
        facade_prefix + "pub extern crate lib_walk as walk;\npub extern crate other;\n",
    )
    _write(root, "app/src/lib.rs", app)
    return {
        (src.removeprefix("ws.app.src.lib."), dst.removeprefix("ws."), p["resolution"])
        for src, rel, dst, p in _index(root, MagicMock()).edges
        if rel == "CALLS" and src.startswith("ws.app.src.lib.")
    }


def test_crate_path_on_field_and_inline_import(tmp_path: Path) -> None:
    calls = _workspace(
        tmp_path / "ws",
        """pub struct Haystack { dent: lib_walk::Entry }
impl Haystack { pub fn get(&self) -> u32 { self.dent.path() } }
pub fn visit(hay: &Haystack) -> u32 { hay.dent.path() }
#[cfg(test)]
mod tests {
    use lib_walk::Entry;
    #[test] fn imported() { let x = Entry::new(); x.path(); }
}
""",
    )
    assert calls == {
        ("Haystack.get", "real.src.walk.Entry.path", "exact"),
        ("visit", "real.src.walk.Entry.path", "exact"),
        ("tests.imported", "real.src.walk.Entry.new", "exact"),
        ("tests.imported", "real.src.walk.Entry.path", "exact"),
    }


def test_public_crate_aliases_keep_their_own_methods(tmp_path: Path) -> None:
    calls = _workspace(
        tmp_path / "ws",
        """pub fn first() -> u32 {
    let a = facade::walk::Entry::new();
    a.next().path()
}
pub fn second() -> u32 {
    let b = facade::other::Entry::new();
    b.next().path()
}
""",
    )
    assert calls == {
        (caller, f"{owner}.Entry.{method}", "exact")
        for caller, owner in (("first", "real.src.walk"), ("second", "other.src.lib"))
        for method in ("new", "next", "path")
    }


def test_ambiguous_or_test_only_receiver_cannot_claim_exact_call(
    tmp_path: Path,
) -> None:
    calls = _workspace(
        tmp_path / "ws",
        """fn uncertain(x: Entry) { x.path(); }
fn missing(x: crate::absent::Entry) { x.path(); }
fn outside(x: TestOnly) { x.path(); }
fn ambiguous_static() { let _ = Entry::new(); }
fn test_helper() { let _ = TestOnly::new(); }
""",
    )
    assert not any(resolution == "exact" for _, _, resolution in calls)


def test_return_path_distinguishes_conversion_from_builder(tmp_path: Path) -> None:
    calls = _workspace(
        tmp_path / "ws",
        """pub struct Entry;
impl Entry { pub fn path(&self) {} }
mod a {
    pub struct Entry;
    impl Entry {
        pub fn path(&self) {}
        pub fn convert(&self) -> crate::Entry { crate::Entry }
    }
}
pub fn check(x: &crate::a::Entry) { x.convert().path(); }
""",
    )
    assert ("check", "app.src.lib.Entry.path", "exact") in calls
    assert ("check", "app.src.lib.a.Entry.path", "exact") not in calls


def test_relative_field_path_starts_in_declaring_module(tmp_path: Path) -> None:
    calls = _workspace(
        tmp_path / "ws",
        """pub struct Entry;
impl Entry { pub fn path(&self) {} }
mod a {
    pub struct Entry;
    impl Entry { pub fn path(&self) {} }
    pub struct Holder { pub item: self::Entry }
}
pub fn check(x: &crate::a::Holder) { x.item.path(); }
""",
    )
    assert ("check", "app.src.lib.a.Entry.path", "exact") in calls
    assert ("check", "app.src.lib.Entry.path", "exact") not in calls


def test_extern_crate_alias_ignores_a_local_module(tmp_path: Path) -> None:
    calls = _workspace(
        tmp_path / "ws",
        "pub fn check() { let x = facade::walk::Entry::new(); x.path(); }",
        facade_prefix="""mod lib_walk {
    pub struct Entry;
    impl Entry { pub fn new() -> Self { Entry } pub fn path(&self) {} }
}
""",
    )
    assert calls == {
        ("check", "real.src.walk.Entry.new", "exact"),
        ("check", "real.src.walk.Entry.path", "exact"),
    }
