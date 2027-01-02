//! Which stubs an implementation folds, by the lines of their `def`s.

use super::folded;
use crate::engine::py::tests::parse;

fn assert_folded(source: &str, lines: &[usize]) {
    let tree = parse(source);
    let mut found: Vec<usize> = folded(tree.root_node(), source.as_bytes())
        .into_iter()
        .map(|start| source[..start].matches('\n').count() + 1)
        .collect();
    found.sort_unstable();
    assert_eq!(found, lines, "{source}");
}

/// A stub under `decorator` and its implementation, after `head`.
fn pair(head: &str, decorator: &str) -> String {
    format!("{head}\n@{decorator}\ndef f(a: int): ...\ndef f(a): pass\n")
}

#[test]
fn a_stub_folds_by_every_spelling_a_typing_import_gives() {
    for (head, decorator) in [
        ("from typing import overload", "overload"),
        ("from typing import overload as o", "o"),
        ("from typing_extensions import overload", "overload"),
        ("from typing import *", "overload"),
        ("import typing", "typing.overload"),
        ("import typing as t", "t.overload"),
    ] {
        assert_folded(&pair(head, decorator), &[3]);
    }
}

#[test]
fn another_overload_folds_nothing() {
    for (head, decorator) in [
        ("from mine import overload", "overload"),
        ("import typing", "overload"),
        ("from typing import overload; overload = 1", "overload"),
        (
            "from typing import overload; from x import overload",
            "overload",
        ),
        ("import typing as t; del t", "t.overload"),
        ("", "overload"),
    ] {
        assert_folded(&pair(head, decorator), &[]);
    }
}

#[test]
fn only_an_implementation_that_follows_in_the_same_block_folds() {
    let head = "from typing import overload\n";
    let stub = "@overload\ndef f(a: int): ...\n";
    assert_folded(&format!("{head}{stub}{stub}def f(a): pass\n"), &[3, 5]);
    assert_folded(&format!("{head}{stub}{stub}"), &[]);
    assert_folded(&format!("{head}def f(a): pass\n{stub}"), &[]);
    assert_folded(&format!("{head}{stub}def g(a): pass\n"), &[]);
    assert_folded(&format!("{head}{stub}if x:\n    def f(a): pass\n"), &[]);
}

#[test]
fn a_guarded_import_counts_only_where_every_branch_is_typings() {
    let guarded = |other: &str| {
        pair(
            &format!("try:\n    from typing import overload\nexcept ImportError:\n    {other}"),
            "overload",
        )
    };
    assert_folded(&guarded("from typing_extensions import overload"), &[6]);
    assert_folded(&guarded("overload = None"), &[]);
}

#[test]
fn a_functions_body_sees_what_its_module_binds_later_and_a_classs_does_not() {
    let import = "from typing import overload\n";
    let inside = "    @overload\n    def m(a: int): ...\n    def m(a): pass\n";
    let (class, function) = (format!("class C:\n{inside}"), format!("def g():\n{inside}"));
    assert_folded(&format!("{import}{class}overload = 1\n"), &[4]);
    assert_folded(&format!("{import}{function}overload = 1\n"), &[]);
    assert_folded(&format!("{function}{import}"), &[3]);
    assert_folded(&class, &[]);
}
