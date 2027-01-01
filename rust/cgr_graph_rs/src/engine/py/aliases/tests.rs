//! What a class body binds besides its methods' own names.

use super::scan;
use crate::engine::go::extract::text;
use crate::engine::py::extract::Definitions;
use crate::engine::py::syntax as py;
use crate::engine::py::tests::parse;

/// Each aliased method's name and line with its other names, and the names
/// that hold no method.
fn scanned(body: &str) -> (Vec<(String, usize, Vec<String>)>, Vec<String>) {
    let indented: String = body.lines().map(|line| format!("    {line}\n")).collect();
    let source = format!("class C:\n{indented}");
    let tree = parse(&source);
    let definitions = Definitions::of(tree.root_node(), source.as_bytes());
    let class = &definitions.all[0];
    let block = class.node.child_by_field_name(py::FIELD_BODY).unwrap();
    let found = scan(block, source.as_bytes());
    let aliased = definitions.all.iter().filter_map(|method| {
        let names = found.aliases.get(&method.node.id())?;
        let name = method.node.child_by_field_name(py::FIELD_NAME)?;
        let line = method.node.start_position().row;
        Some((text(name, source.as_bytes()), line, names.clone()))
    });
    (aliased.collect(), found.non_method)
}

fn assert_scan(body: &str, aliased: &[(&str, usize, &[&str])], non_method: &[&str]) {
    let owned = |names: &[&str]| {
        names
            .iter()
            .map(|name| (*name).to_owned())
            .collect::<Vec<_>>()
    };
    let expected: Vec<_> = aliased
        .iter()
        .map(|(name, line, names)| ((*name).to_owned(), *line, owned(names)))
        .collect();
    assert_eq!(scanned(body), (expected, owned(non_method)), "{body}");
}

#[test]
fn a_name_bound_to_a_method_defined_before_it_is_the_methods() {
    assert_scan(
        "def a(self): pass\nb = c = a",
        &[("a", 1, &["b", "c"])],
        &[],
    );
    assert_scan("b = a\ndef a(self): pass", &[], &["b"]);
    assert_scan(
        "def a(self): pass\nb = (a if x else None) or d",
        &[("a", 1, &["b"])],
        &[],
    );
}

#[test]
fn a_later_binding_replaces_an_alias() {
    assert_scan("def a(self): pass\nb = a\nb = 1", &[], &["b"]);
    assert_scan("def a(self): pass\nb = a\ndef b(self): pass", &[], &[]);
    assert_scan("def a(self): pass\na = a", &[], &[]);
}

#[test]
fn a_binding_that_may_not_run_adds_to_what_a_name_holds() {
    assert_scan(
        "def a(self): pass\nif x:\n    b = a\nelse:\n    b = None",
        &[("a", 1, &["b"])],
        &[],
    );
    assert_scan("if x:\n    a = 1", &[], &[]);
    assert_scan(
        "if x:\n    def a(self): pass\nelse:\n    def a(self): pass\nb = a",
        &[("a", 2, &["b"]), ("a", 4, &["b"])],
        &[],
    );
}

#[test]
fn values_are_the_names_that_hold_no_method() {
    assert_scan(
        "x = 1\ny: int = 2\nz: str\n(a, b) = c",
        &[],
        &["a", "b", "x", "y"],
    );
    assert_scan("class D: pass\nx.y = 1", &[], &[]);
    assert_scan("x = 1\nclass x: pass", &[], &[]);
}
