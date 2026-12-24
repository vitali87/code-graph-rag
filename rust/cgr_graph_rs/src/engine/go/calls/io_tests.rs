//! The callers the call pass lists for the I/O group's walks (`io`): where
//! each lies, its label and class context, its parameter slots and the
//! callee of each call the flow walk may ask of, as Python's call pass hands
//! them to those walks. `codebase_rag/tests/test_go_engine_io_view.py` holds
//! the walks' graph on them to Python's on every Go test of the group.

use super::io::{parameter_slots, IoCaller, Slots};
use super::resolve::Resolution;
use super::tests::calls_listing;
use super::view::SiteFacts;
use super::Calls;
use crate::engine::go::go_parser;
use crate::engine::go::syntax::{FUNCTION_DECLARATION, METHOD_DECLARATION, SOURCE_FILE};
use crate::engine::merge::Label;

const FILE: &str = "p/a.go";
const MODULE: &str = "proj.p.a";
const SOURCE: &str = "package p

import \"os\"

var home = os.Getenv(\"HOME\")

type T struct{ name string }

func id(s string) string { return s }

func get() func(string) string { return id }

func (t *T) Save(path string, rest ...string) {
\tdata := id(t.name)
\tfunc(s string) { os.Remove(s) }(data)
\tget()(data)
\t(id)(data)
\tt.Save(path)
}
";

fn listed(threads: usize, name: &str, io: bool) -> Calls {
    calls_listing(threads, name, &[(FILE, SOURCE)], &SiteFacts::default(), io)
}

fn callers(found: &Calls) -> &[IoCaller] {
    &found.files[0].callers
}

fn caller<'c>(found: &'c Calls, qualified_name: &str) -> &'c IoCaller {
    callers(found)
        .iter()
        .find(|caller| caller.qualified_name == qualified_name)
        .unwrap_or_else(|| panic!("no caller {qualified_name}"))
}

/// The line from 1 and byte column where `needle` first starts in `SOURCE`.
fn at(needle: &str) -> (usize, usize) {
    let offset = SOURCE.find(needle).unwrap();
    let before = &SOURCE[..offset];
    let line = before.matches('\n').count() + 1;
    let column = offset - before.rfind('\n').map_or(0, |newline| newline + 1);
    (line, column)
}

/// The callee the caller lists at the call keyed `(where, name)`.
fn callee(caller: &IoCaller, needle: &str, name: &str) -> Option<(Label, String)> {
    let (line, column) = at(needle);
    let (_, found, _) = caller
        .callees
        .iter()
        .find(|((at_line, at_column, at_name), ..)| {
            (*at_line, *at_column, at_name.as_str()) == (line, column, name)
        })
        .unwrap_or_else(|| panic!("no call keyed {line}:{column} {name}"));
    found.clone()
}

fn slots_of(source: &str) -> Slots {
    let mut parser = go_parser().unwrap();
    let tree = parser.parse(source, None).unwrap();
    let root = tree.root_node();
    let mut cursor = root.walk();
    let function = root
        .named_children(&mut cursor)
        .find(|node| matches!(node.kind(), FUNCTION_DECLARATION | METHOD_DECLARATION))
        .unwrap_or(root);
    parameter_slots(function, source.as_bytes())
}

fn named(names: &[&str]) -> Vec<Option<String>> {
    names.iter().map(|name| Some((*name).to_owned())).collect()
}

#[test]
fn parameter_slots_hold_one_slot_per_formal_parameter() {
    let cases: [(&str, Slots); 7] = [
        (
            "func f(a, b int, c string) {}",
            (named(&["a", "b", "c"]), None),
        ),
        ("func f(int, string) {}", (vec![None, None], None)),
        (
            "func f(a int, rest ...string) {}",
            (named(&["a", "rest"]), Some(1)),
        ),
        ("func f(int, ...string) {}", (vec![None, None], Some(1))),
        // The receiver is not a slot a call's arguments fill.
        ("func (t T) m(x int) {}", (named(&["x"]), None)),
        ("func f() {}", (Vec::new(), None)),
        // The file's module-scope pass has none.
        ("var x = 1", (Vec::new(), None)),
    ];
    for (declaration, expected) in cases {
        assert_eq!(
            slots_of(&format!("package p\n\n{declaration}\n")),
            expected,
            "{declaration}"
        );
    }
}

#[test]
fn each_caller_is_listed_where_the_call_pass_walks_it() {
    let found = listed(2, "io_callers", true);
    let listed: Vec<(&str, &str, &str, Option<&str>)> = callers(&found)
        .iter()
        .map(|caller| {
            (
                caller.kind.as_str(),
                caller.qualified_name.as_str(),
                caller.label,
                caller.class_context.as_deref(),
            )
        })
        .collect();
    assert_eq!(
        listed,
        [
            (FUNCTION_DECLARATION, "proj.p.a.id", "Function", None),
            (FUNCTION_DECLARATION, "proj.p.a.get", "Function", None),
            (
                METHOD_DECLARATION,
                "proj.p.a.T.Save",
                "Method",
                Some("proj.p.a.T")
            ),
            (SOURCE_FILE, MODULE, "Module", None),
        ]
    );
    let save = caller(&found, "proj.p.a.T.Save");
    let start = SOURCE.find("func (t *T)").unwrap();
    assert_eq!(
        (save.start_byte, &SOURCE[save.end_byte - 1..save.end_byte]),
        (start, "}")
    );
    assert_eq!(save.slots, (named(&["path", "rest"]), Some(1)));
    let module = caller(&found, MODULE);
    assert_eq!((module.start_byte, module.end_byte), (0, SOURCE.len()));
}

#[test]
fn each_call_is_keyed_and_bound_as_the_flow_walk_resolves_it() {
    let found = listed(2, "io_callees", true);
    let save = caller(&found, "proj.p.a.T.Save");
    let function = |qn: &str| Some((Label::Function, qn.to_owned()));
    // By the callee's name token, as the type checker keys a site.
    assert_eq!(callee(save, "id(t.name)", "id"), function("proj.p.a.id"));
    assert_eq!(
        callee(save, "Save(path)", "Save"),
        Some((Label::Method, "proj.p.a.T.Save".to_owned()))
    );
    assert_eq!(callee(save, "get()(", "get"), function("proj.p.a.get"));
    // Resolved by the callee's whole text, as the flow walk names it: a
    // parenthesised name, a call's result and a literal bind nothing.
    assert_eq!(callee(save, "id)(data)", "id"), None);
    assert_eq!(callee(save, "get()(", "get()"), None);
    let literal = "func(s string) { os.Remove(s) }";
    assert_eq!(callee(save, literal, literal), None);
    // A literal's calls are its enclosing caller's.
    assert_eq!(callee(save, "Remove(s)", "Remove"), None);
    assert!(save
        .callees
        .iter()
        .all(|(_, _, verdict)| *verdict == Resolution::Exact));
    // The module's pass reads its own calls, never a function's.
    let module = caller(&found, MODULE);
    let names: Vec<&str> = module
        .callees
        .iter()
        .map(|((_, _, name), ..)| name.as_str())
        .collect();
    assert_eq!(names, ["Getenv"]);
}

#[test]
fn listing_the_callers_leaves_the_rows_as_they_are() {
    let without = listed(2, "io_off", false);
    let with = listed(2, "io_on", true);
    assert!(callers(&without).is_empty());
    let file = |found: &Calls| {
        let file = &found.files[0];
        (
            file.rows.clone(),
            file.unresolved.clone(),
            file.flow.clone(),
        )
    };
    assert_eq!(file(&without), file(&with));
    assert_eq!(without.flow_rows, with.flow_rows);
}

#[test]
fn the_callers_are_the_same_on_any_number_of_threads() {
    let one = listed(1, "io_threads_one", true);
    for threads in [2, 4] {
        let other = listed(threads, &format!("io_threads_{threads}"), true);
        assert_eq!(callers(&one), callers(&other), "{threads} threads");
    }
}
