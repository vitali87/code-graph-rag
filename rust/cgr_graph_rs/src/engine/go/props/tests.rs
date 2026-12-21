//! The node properties extraction reads, on the corners of each: the
//! highlights query's modifiers, parameters with no name or a variadic one,
//! results, receivers, types and their fields, and the rows the fold names.
//! The expected values are what pass 2 writes for the same sources;
//! `codebase_rag/tests/test_go_engine_definition_props.py` compares the two
//! on every Go snippet the tests write.

use std::collections::BTreeSet;
use std::fs;

use tree_sitter::Tree;

use super::super::builds::Expr;
use super::super::extract::{extract, extract_with, Extracted};
use super::super::imports::ModulePath;
use super::super::{go_parser, GO_LANGUAGE};
use super::*;
use crate::engine::ignore::IgnoreRules;
use crate::engine::merge::{NamingInputs, NamingRules, ProjectIndex};
use crate::engine::tests::Scratch;
use crate::engine::Engine;
use crate::trees::tests::rules;

const PROJECT: &str = "proj";

fn parse(source: &[u8]) -> Tree {
    go_parser().unwrap().parse(source, None).unwrap()
}

fn read(source: &str) -> Extracted {
    let tree = parse(source.as_bytes());
    extract_with(
        tree.root_node(),
        source.as_bytes(),
        Expr::always(),
        Some(&rules()),
    )
}

/// Each definition's name and properties, in the order extraction found
/// them, with each receiver method's after them.
fn definitions(source: &str) -> Vec<(String, Label, Properties)> {
    let extracted = read(source);
    let props = extracted.go.props.clone().unwrap();
    let mut found: Vec<(String, Label, Properties)> = props
        .definitions
        .into_iter()
        .map(|(at, definition)| {
            (
                extracted.definitions[at].name.clone(),
                definition.label,
                definition.properties,
            )
        })
        .collect();
    found.extend(extracted.go.receivers.iter().filter_map(|receiver| {
        Some((
            receiver.name.clone()?,
            Label::Method,
            receiver.props.clone()?,
        ))
    }));
    found
}

fn props_of(source: &str, name: &str) -> Properties {
    definitions(source)
        .into_iter()
        .find(|(found, _, _)| found == name)
        .unwrap_or_else(|| panic!("no definition {name}"))
        .2
}

fn value<'a>(properties: &'a Properties, key: &str) -> Option<&'a Value> {
    properties
        .iter()
        .find(|(held, _)| *held == key)
        .map(|(_, value)| value)
}

fn list(items: &[&str]) -> Value {
    Value::List(items.iter().map(|item| (*item).to_owned()).collect())
}

fn text(item: &str) -> Value {
    Value::Text(item.to_owned())
}

#[test]
fn a_function_carries_what_pass_2_writes_in_its_order() {
    let source = "package p\n\n// F does.\nfunc F(a, b int, xs ...string) (n int, err error) {\n\
                  \treturn 0, nil\n}\n";
    let properties = props_of(source, "F");
    let keys: Vec<&str> = properties.iter().map(|(key, _)| *key).collect();

    assert_eq!(
        keys,
        [
            NAME,
            MODIFIERS,
            DECORATORS,
            START_LINE,
            START_COL,
            NAME_START_LINE,
            NAME_START_COL,
            END_LINE,
            DOCSTRING,
            IS_EXPORTED,
            POSITIONAL_PARAMS,
            RETURN_TYPE,
            PARAM_TYPES,
            FIRST_RETURN_TYPE,
            AST_FINGERPRINT,
            AST_FINGERPRINT_NODES,
            AST_BRANCH_FINGERPRINTS,
            ANCHOR_HASH,
        ]
    );
    assert_eq!(value(&properties, NAME), Some(&text("F")));
    assert_eq!(value(&properties, START_LINE), Some(&Value::Number(4)));
    assert_eq!(value(&properties, START_COL), Some(&Value::Number(0)));
    assert_eq!(value(&properties, NAME_START_COL), Some(&Value::Number(5)));
    assert_eq!(value(&properties, END_LINE), Some(&Value::Number(6)));
    assert_eq!(value(&properties, DOCSTRING), Some(&text("F does.")));
    assert_eq!(value(&properties, IS_EXPORTED), Some(&Value::Bool(true)));
    assert_eq!(
        value(&properties, POSITIONAL_PARAMS),
        Some(&list(&["a", "b", "...xs"]))
    );
    assert_eq!(
        value(&properties, RETURN_TYPE),
        Some(&text("(n int, err error)"))
    );
    assert_eq!(
        value(&properties, PARAM_TYPES),
        Some(&list(&["int", "int", "...string"]))
    );
    assert_eq!(value(&properties, FIRST_RETURN_TYPE), Some(&text("int")));
    assert!(value(&properties, ANCHOR_HASH).is_some());
}

#[test]
fn modifiers_are_the_header_keywords_the_highlights_query_captures() {
    let source = "package p\n\n\
                  func F(c chan int, m map[string]func() error, i interface{}) <-chan struct{} \
                  { for range c {}; go func() {}(); return nil }\n\n\
                  func G()\n\n\
                  type R struct {\n\tc chan int\n\tm map[string]int\n\tf func()\n}\n\n\
                  type I interface{ M(c chan int) map[int]int }\n\n\
                  type A = map[string]int\n";

    // `interface` and `struct` are never modifiers; the body's `for`, `go`
    // and `range` are past the header.
    assert_eq!(
        value(&props_of(source, "F"), MODIFIERS),
        Some(&list(&["func", "chan", "map"]))
    );
    assert_eq!(
        value(&props_of(source, "G"), MODIFIERS),
        Some(&list(&["func"]))
    );
    assert_eq!(
        value(&props_of(source, "R"), MODIFIERS),
        Some(&list(&["chan", "map", "func"]))
    );
    assert_eq!(
        value(&props_of(source, "I"), MODIFIERS),
        Some(&list(&["chan", "map"]))
    );
    assert_eq!(
        value(&props_of(source, "A"), MODIFIERS),
        Some(&list(&["map"]))
    );
    // A method spec is ingested without the queries.
    assert_eq!(value(&props_of(source, "M"), MODIFIERS), Some(&list(&[])));
    assert_eq!(value(&props_of(source, "F"), DECORATORS), Some(&list(&[])));
}

#[test]
fn the_highlights_query_compiles_and_captures_keywords() {
    let query = highlights().expect("Go's highlights query compiles");

    assert!(query.capture_names().contains(&CAPTURE_KEYWORD));
}

#[test]
fn a_parameter_without_a_name_keeps_its_place() {
    let source = "package p\n\n\
                  func A(int, string) {}\n\n\
                  func B(...int) {}\n\n\
                  func C(a int /* one */, b /* two */ int, // three\n\tc int) {}\n\n\
                  func D() {}\n\n\
                  func E(a, b int,) (x, y string,) { return }\n";

    assert_eq!(
        value(&props_of(source, "A"), POSITIONAL_PARAMS),
        Some(&list(&["_", "_"]))
    );
    assert_eq!(
        value(&props_of(source, "B"), POSITIONAL_PARAMS),
        Some(&list(&["..._"]))
    );
    assert_eq!(
        value(&props_of(source, "B"), PARAM_TYPES),
        Some(&list(&["...int"]))
    );
    assert_eq!(
        value(&props_of(source, "C"), POSITIONAL_PARAMS),
        Some(&list(&["a", "b", "c"]))
    );
    assert_eq!(
        value(&props_of(source, "D"), POSITIONAL_PARAMS),
        Some(&list(&[]))
    );
    assert_eq!(value(&props_of(source, "D"), RETURN_TYPE), None);
    assert_eq!(value(&props_of(source, "D"), PARAM_TYPES), Some(&list(&[])));
    assert_eq!(
        value(&props_of(source, "E"), RETURN_TYPE),
        Some(&text("(x, y string,)"))
    );
}

#[test]
fn a_parameter_list_with_an_error_in_it_has_no_slots() {
    let source = "package p\n\nfunc F(a b c) {}\n";

    assert_eq!(value(&props_of(source, "F"), POSITIONAL_PARAMS), None);
}

#[test]
fn results_name_their_first_and_chained_types() {
    let source = "package p\n\n\
                  func L() *pkg.Item { return nil }\n\n\
                  func M() (*pkg.Item, error) { return nil, nil }\n\n\
                  func N() []Item { return nil }\n\n\
                  func P[T any]() T { var t T; return t }\n";

    let l = props_of(source, "L");
    assert_eq!(value(&l, FIRST_RETURN_TYPE), Some(&text("pkg.Item")));
    assert_eq!(value(&l, CHAIN_RETURN_TYPE), Some(&text("pkg.Item")));
    let m = props_of(source, "M");
    assert_eq!(value(&m, FIRST_RETURN_TYPE), Some(&text("pkg.Item")));
    assert_eq!(value(&m, CHAIN_RETURN_TYPE), None);
    let n = props_of(source, "N");
    assert_eq!(value(&n, FIRST_RETURN_TYPE), None);
    assert_eq!(value(&n, CHAIN_RETURN_TYPE), None);
    // A type parameter is what the call's argument stands for.
    let p = props_of(source, "P");
    assert_eq!(value(&p, FIRST_RETURN_TYPE), Some(&text("T")));
    assert_eq!(value(&p, CHAIN_RETURN_TYPE), None);
}

#[test]
fn a_method_carries_no_modifiers_and_no_first_result() {
    let source = "package p\n\ntype T struct{}\n\n\
                  // Get gets.\nfunc (t *T)\n\tGet(x int) *T { return t }\n\n\
                  func (b Box[V]) Value() V { return b.v }\n";

    let get = props_of(source, "Get");
    assert_eq!(value(&get, MODIFIERS), Some(&list(&[])));
    assert_eq!(value(&get, DOCSTRING), Some(&text("Get gets.")));
    assert_eq!(value(&get, START_LINE), Some(&Value::Number(6)));
    assert_eq!(value(&get, NAME_START_LINE), Some(&Value::Number(7)));
    assert_eq!(value(&get, NAME_START_COL), Some(&Value::Number(1)));
    assert_eq!(value(&get, POSITIONAL_PARAMS), Some(&list(&["x"])));
    assert_eq!(value(&get, CHAIN_RETURN_TYPE), Some(&text("T")));
    assert_eq!(value(&get, FIRST_RETURN_TYPE), None);
    // The receiver's type parameter is no type a call lands on.
    assert_eq!(value(&props_of(source, "Value"), CHAIN_RETURN_TYPE), None);
}

#[test]
fn a_type_carries_its_embeds_and_fields() {
    let source = "package p\n\nimport \"io\"\n\n\
                  type S struct {\n\tA, B int\n\t*io.PipeReader\n\tC []map[string]*Plain\n\
                  \tA string\n}\n\n\
                  type Empty interface{}\n\n\
                  type RW interface {\n\tio.Reader\n\t~int | ~string\n\tClose() error\n}\n\n\
                  type Plain int\n\n\
                  type \u{c9}clair struct{}\n\ntype \u{e9}clair struct{}\n";

    let s = props_of(source, "S");
    assert_eq!(value(&s, EMBEDS), None);
    assert_eq!(value(&s, BASE_TYPES), Some(&list(&["io.PipeReader"])));
    // An embedded field keeps its package qualifier as part of its type.
    assert_eq!(
        value(&s, FIELD_TYPES),
        Some(&list(&[
            "A\tstring",
            "B\tint",
            "C\tstring",
            "PipeReader\tio.PipeReader"
        ]))
    );
    assert_eq!(value(&s, NAME_START_LINE), None);
    assert_eq!(value(&s, AST_FINGERPRINT), None);
    assert!(value(&s, ANCHOR_HASH).is_some());
    assert_eq!(value(&props_of(source, "Empty"), EMBEDS), Some(&list(&[])));
    assert_eq!(
        value(&props_of(source, "RW"), EMBEDS),
        Some(&list(&["io.Reader", "~int | ~string"]))
    );
    assert_eq!(value(&props_of(source, "Plain"), FIELD_TYPES), None);
    assert_eq!(
        value(&props_of(source, "\u{c9}clair"), IS_EXPORTED),
        Some(&Value::Bool(true))
    );
    assert_eq!(
        value(&props_of(source, "\u{e9}clair"), IS_EXPORTED),
        Some(&Value::Bool(false))
    );
}

#[test]
fn reading_the_properties_changes_nothing_else_the_summary_holds() {
    let source = "// Package p.\npackage p\n\ntype T struct{ a int }\n\n\
                  func (t T) M() int { return t.a }\n\nfunc F() T { return T{} }\n\n\
                  type I interface{ N() }\n";
    let tree = parse(source.as_bytes());
    let plain = extract(tree.root_node(), source.as_bytes(), Expr::always());
    let mut read = read(source);

    assert_eq!(plain.go.props, None);
    assert!(plain
        .go
        .receivers
        .iter()
        .all(|receiver| receiver.props.is_none()));
    let props = read.go.props.take().unwrap();
    assert_eq!(props.docstring.as_deref(), Some("Package p."));
    assert_eq!(
        props
            .definitions
            .iter()
            .map(|(at, _)| *at)
            .collect::<Vec<_>>(),
        (0..read.definitions.len()).collect::<Vec<_>>()
    );
    for receiver in &mut read.go.receivers {
        assert!(receiver.props.take().is_some());
    }
    assert_eq!(read, plain);
}

fn naming() -> NamingRules {
    NamingRules::new(
        vec![(".go".to_owned(), GO_LANGUAGE.to_owned())],
        &[],
        Vec::new(),
        ".d.",
        Vec::new(),
        ".ipynb".to_owned(),
    )
}

/// `files` written under a fresh folder, in this order, then indexed on
/// `threads` threads, read for their properties or not.
fn indexed(threads: usize, name: &str, files: &[(&str, &str)], with: bool) -> ProjectIndex {
    let scratch = Scratch::new(name);
    for (rel, text) in files {
        let path = scratch.0.join(rel);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, text).unwrap();
    }
    let claims = files
        .iter()
        .enumerate()
        .map(|(at, (rel, _))| (at, (*rel).to_owned(), GO_LANGUAGE.to_owned()))
        .collect();
    let ignore = IgnoreRules::new([""; 0], [""; 0]);
    let naming = naming();
    let inputs = NamingInputs {
        root: &scratch.0,
        project_name: PROJECT,
        rules: &ignore,
        naming: &naming,
        dot_suffix: false,
    };
    let module_paths: [ModulePath; 0] = [];
    let rules = rules();
    Engine::new(threads)
        .unwrap()
        .go_index_with(
            claims,
            &inputs,
            &module_paths,
            Vec::new(),
            with.then_some(&rules),
        )
        .unwrap()
}

const FILES: [(&str, &str); 3] = [
    (
        "a/a.go",
        "// Package a.\npackage a\n\ntype T struct{}\n\nfunc F() {}\n\nfunc F() {}\n",
    ),
    (
        "a/b.go",
        "package a\n\nfunc (t T) M() {}\n\ntype I interface{ M() }\n",
    ),
    ("a/c_linux.go", "package a\n\nfunc (t T) M() {}\n"),
];

/// Each file's rows as `(label, qualified name)`, in order.
fn rows(index: &ProjectIndex) -> Vec<(String, Vec<(&'static str, String)>)> {
    index
        .go
        .definition_rows
        .iter()
        .map(|(path, rows)| {
            (
                path.clone(),
                rows.iter()
                    .map(|row| (row.label, row.qualified_name.clone()))
                    .collect(),
            )
        })
        .collect()
}

#[test]
fn the_fold_names_each_row_as_the_registry_names_its_definition() {
    let index = indexed(1, "props-fold", &FILES, true);

    assert!(index.go.props_read);
    assert_eq!(
        rows(&index),
        [
            (
                "a/a.go".to_owned(),
                vec![
                    (MODULE, "proj.a.a".to_owned()),
                    ("Function", "proj.a.a.F".to_owned()),
                    ("Function", "proj.a.a.F@8".to_owned()),
                    ("Class", "proj.a.a.T".to_owned()),
                ]
            ),
            (
                "a/b.go".to_owned(),
                vec![
                    (MODULE, "proj.a.b".to_owned()),
                    ("Interface", "proj.a.b.I".to_owned()),
                    ("Method", "proj.a.b.I.M".to_owned()),
                    ("Method", "proj.a.a.T.M".to_owned()),
                ]
            ),
            (
                "a/c_linux.go".to_owned(),
                vec![
                    (MODULE, "proj.a.c_linux".to_owned()),
                    ("Method", "proj.a.a.T.M@3".to_owned()),
                ]
            ),
        ]
    );
    let registered: BTreeSet<&str> = index
        .registry
        .registered()
        .iter()
        .map(|entry| entry.qualified_name.as_str())
        .collect();
    for (_, rows) in &index.go.definition_rows {
        for row in rows.iter().filter(|row| row.label != MODULE) {
            assert!(registered.contains(row.qualified_name.as_str()));
            assert_eq!(
                row.properties.first(),
                Some(&(QUALIFIED_NAME, text(&row.qualified_name)))
            );
        }
    }
    let module = &index.go.definition_rows["a/a.go"][0];
    assert_eq!(
        module.properties,
        vec![
            (QUALIFIED_NAME, text("proj.a.a")),
            (NAME, text("a.go")),
            (DOCSTRING, text("Package a.")),
            (GO_PACKAGE, text("a")),
        ]
    );
}

#[test]
fn an_index_read_without_the_rules_holds_no_rows() {
    let index = indexed(1, "props-none", &FILES, false);

    assert!(!index.go.props_read);
    assert!(index.go.definition_rows.is_empty());
}

#[test]
fn the_rows_are_the_same_on_any_number_of_threads() {
    let one = indexed(1, "props-one", &FILES, true);

    for threads in [2, 4, 0] {
        let name = format!("props-{threads}");
        let many = indexed(threads, &name, &FILES, true);
        assert_eq!(many.go.definition_rows, one.go.definition_rows);
    }
}

#[test]
fn the_names_and_keywords_are_each_listed_once() {
    let names: BTreeSet<&str> = NAMES.iter().map(|(name, _)| *name).collect();
    let keywords: BTreeSet<&str> = EXCLUDED_KEYWORDS.iter().copied().collect();

    assert_eq!(names.len(), NAMES.len());
    assert_eq!(keywords.len(), EXCLUDED_KEYWORDS.len());
}
