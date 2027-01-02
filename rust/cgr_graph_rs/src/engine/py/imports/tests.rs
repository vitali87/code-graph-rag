//! The imports a module writes and whether each runs with it, on the corners
//! of each rule. The expected values are Python's, as `dunder_all`'s tests
//! have it.

use super::super::tests::parse;
use super::*;

fn read(source: &str) -> Vec<ImportStatement> {
    imports(parse(source).root_node(), source.as_bytes()).0
}

/// Whether and why the one import of `source` does not run.
fn scope(source: &str) -> Option<Scope> {
    let read = read(source);
    assert_eq!(read.len(), 1, "{source}");
    read[0].scope
}

fn from(dots: usize, module: &str, items: &[(&str, &str)], star: bool) -> Written {
    let item = |(name, local): &(&str, &str)| Item {
        name: (*name).to_owned(),
        local: (*local).to_owned(),
    };
    Written::From {
        dots,
        module: module.to_owned(),
        items: items.iter().map(item).collect(),
        star,
    }
}

#[test]
fn imports_read_as_they_are_written() {
    let read = read(concat!(
        "from ..a.b import (c, d as e,)\n",
        "import os.path, sys as system\n",
        "from . import f\n",
        "from g import *\n",
        "if x:\n    import h\n",
    ));
    let plain = |site, conditional, written| ImportStatement {
        site,
        scope: None,
        conditional,
        written,
    };
    let modules = |modules: &[(&str, Option<&str>)]| {
        let owned =
            |(name, alias): &(&str, Option<&str>)| ((*name).to_owned(), alias.map(str::to_owned));
        Written::Modules(modules.iter().map(owned).collect())
    };
    assert_eq!(
        read,
        [
            plain(
                (2, 0, 2, 29),
                false,
                modules(&[("os.path", None), ("sys", Some("system"))])
            ),
            plain((6, 4, 6, 12), true, modules(&[("h", None)])),
            plain(
                (1, 0, 1, 30),
                false,
                from(2, "a.b", &[("c", "c"), ("d", "e")], false)
            ),
            plain((3, 0, 3, 15), false, from(1, "", &[("f", "f")], false)),
            plain((4, 0, 4, 15), false, from(0, "g", &[], true)),
        ]
    );
}

#[test]
fn an_import_runs_with_its_module_unless_a_body_or_the_flag_holds_it() {
    for (source, expected) in [
        ("class C:\n    import a\n", None),
        ("def f():\n    import a\n", Some(Scope::Function)),
        (
            "def f():\n    class C:\n        import a\n",
            Some(Scope::Function),
        ),
        (
            "if TYPE_CHECKING:\n    import a\n",
            Some(Scope::TypeChecking),
        ),
        (
            "if typing.TYPE_CHECKING:\n    import a\n",
            Some(Scope::TypeChecking),
        ),
        ("if settings.TYPE_CHECKING:\n    import a\n", None),
        ("if TYPE_CHECKING:\n    pass\nelse:\n    import a\n", None),
        (
            "if not TYPE_CHECKING:\n    pass\nelse:\n    import a\n",
            Some(Scope::TypeChecking),
        ),
        (
            "if x:\n    pass\nelif TYPE_CHECKING:\n    import a\n",
            Some(Scope::TypeChecking),
        ),
    ] {
        assert_eq!(scope(source), expected, "{source}");
    }
}

#[test]
fn a_test_of_the_flag_goes_by_what_its_name_is_bound_to_there() {
    let guarded = |before: &str, test: &str| {
        let source = format!("{before}if {test}:\n    import last\n");
        read(&source)
            .into_iter()
            .find(|found| matches!(&found.written, Written::Modules(of) if of[0].0 == "last"))
            .map(|found| found.scope.is_some())
    };
    for (before, test, expected) in [
        ("from typing import TYPE_CHECKING as TC\n", "TC", true),
        ("from settings import TYPE_CHECKING as TC\n", "TC", false),
        ("import typing as t\n", "t.TYPE_CHECKING", true),
        ("import typing as t\nt = other\n", "t.TYPE_CHECKING", false),
        ("TYPE_CHECKING = False\n", "TYPE_CHECKING", true),
        ("TYPE_CHECKING = True\n", "TYPE_CHECKING", false),
        ("if x:\n    TYPE_CHECKING = True\n", "TYPE_CHECKING", false),
        ("TYPE_CHECKING, y = False, True\n", "TYPE_CHECKING", true),
        ("def TYPE_CHECKING(): pass\n", "TYPE_CHECKING", false),
        (
            "def f():\n    TYPE_CHECKING = True\n",
            "TYPE_CHECKING",
            true,
        ),
    ] {
        assert_eq!(guarded(before, test), Some(expected), "{before}{test}");
    }
}

#[test]
fn a_statement_that_names_nothing_is_left_out() {
    assert_eq!(read("x = 1\n"), []);
    // Deep nesting is read without a deep stack.
    let deep = format!(
        "x = {}1{}\nimport a\n",
        "(".repeat(5_000),
        ")".repeat(5_000)
    );
    assert_eq!(read(&deep).len(), 1);
}
