//! The type facts, parameters, fields and IMPORTS entries extraction reads,
//! on the corners of each: what an annotation's masking blanks and keeps,
//! the slots of blank, unnamed and variadic parameters, every form of a
//! field, an import map's order; and the rows and pending facts the fold
//! builds from them, by the names it gave the definitions. The expected
//! values are what Python's pass 2 queues and writes for the same sources;
//! `codebase_rag/tests/test_go_engine_definition_facts.py` compares the two
//! on every Go snippet the tests write.

use std::collections::BTreeSet;
use std::fs;

use tree_sitter::{Node, Tree};

use super::super::imports::ModulePath;
use super::super::props::Value;
use super::super::rows::{relationships, RowInputs};
use super::super::{go_parser, language, GO_LANGUAGE};
use super::*;
use crate::engine::ignore::IgnoreRules;
use crate::engine::merge::{NamingInputs, NamingRules, ProjectIndex};
use crate::engine::tests::Scratch;
use crate::engine::Engine;
use crate::trees::tests::rules;

const PROJECT: &str = "proj";
const BOTH: Groups = Groups {
    parameters: true,
    fields: true,
    constant_limit: None,
};

fn parse(source: &str) -> Tree {
    go_parser().unwrap().parse(source.as_bytes(), None).unwrap()
}

/// The first node of `kind` in `tree`, depth first.
fn first<'t>(tree: &'t Tree, kind: &str) -> Node<'t> {
    let mut stack = vec![tree.root_node()];
    while let Some(node) = stack.pop() {
        if node.kind() == kind {
            return node;
        }
        stack.extend(children(node).into_iter().rev());
    }
    panic!("no {kind}");
}

fn facts_of(source: &str, kind: &str) -> Option<TypeFacts> {
    let tree = parse(source);
    type_facts(first(&tree, kind), source.as_bytes(), &Lists::default())
}

fn span(text: &str, row: usize, column: usize) -> Option<Span> {
    Some(Span {
        text: text.to_owned(),
        row,
        column,
    })
}

#[test]
fn a_result_and_each_parameter_are_read_with_their_spans() {
    let source = "package p\n\nfunc F(a, b int, c ...string) (n int, err error) {}\n";

    let found = facts_of(source, "function_declaration").unwrap();

    assert_eq!(found.return_type.as_deref(), Some("(n int, err error)"));
    // The names a result list declares are blanked, its types kept.
    assert_eq!(found.return_span, span("(  int,     error)", 2, 30));
    assert_eq!(
        found.param_types,
        Some(vec!["int".into(), "int".into(), "...string".into()])
    );
    assert_eq!(
        found.param_spans,
        Some(vec![
            span("int", 2, 12),
            span("int", 2, 12),
            span("string", 2, 22)
        ])
    );
}

#[test]
fn a_declared_name_is_blanked_where_a_type_name_is_kept() {
    let source = "package p\n\n\
        func F(s struct{ Item Item }, f func(a Item, xs ...Item) Item) pkg.Item {}\n";

    let found = facts_of(source, "function_declaration").unwrap();

    let spans = found.param_spans.unwrap();
    // A field's name, and a function type's parameter name, declare.
    assert_eq!(spans[0].as_ref().unwrap().text, "struct{      Item }");
    // A variadic parameter's name is no declaration Python blanks.
    assert_eq!(
        spans[1].as_ref().unwrap().text,
        "func(  Item, xs ...Item) Item"
    );
    // The name of a qualified type is a type's.
    assert_eq!(found.return_span.unwrap().text, "pkg.Item");
}

#[test]
fn a_type_parameter_in_scope_is_blanked_but_not_a_qualified_name() {
    let source = "package p\n\n\
        type I[T any] interface {\n\tM(t T, u pkg.T) (T, error)\n}\n\n\
        func G[K comparable, V any](m map[K]V) []V {}\n";

    let method = facts_of(source, "method_elem").unwrap();
    let function = facts_of(source, "function_declaration").unwrap();

    assert_eq!(method.return_span.unwrap().text, "( , error)");
    assert_eq!(
        method.param_spans.unwrap(),
        vec![span(" ", 3, 5), span("pkg.T", 3, 10)]
    );
    assert_eq!(function.return_span, span("[] ", 6, 39));
    assert_eq!(function.param_spans.unwrap(), vec![span("map[ ] ", 6, 30)]);
}

#[test]
fn a_line_break_in_an_annotation_is_kept_where_it_was() {
    let source = "package p\n\nfunc F() (\n\tn int,\n\terr error,\n) {}\n";

    let found = facts_of(source, "function_declaration").unwrap();

    assert_eq!(
        found.return_span.unwrap().text,
        "(\n\t  int,\n\t    error,\n)"
    );
}

#[test]
fn a_definition_with_nothing_to_resolve_queues_nothing() {
    assert_eq!(
        facts_of("package p\n\nfunc F() {}\n", "function_declaration"),
        None
    );
    // An empty result list is a result as written.
    let empty_list = facts_of("package p\n\nfunc F() ( ) {}\n", "function_declaration");
    assert_eq!(
        empty_list,
        Some(TypeFacts {
            return_type: Some("( )".into()),
            param_types: Some(Vec::new()),
            return_span: span("( )", 2, 9),
            param_spans: Some(Vec::new()),
        })
    );
}

#[test]
fn a_recovered_parameter_list_is_read_as_the_parse_left_it() {
    let source = "package p\n\nfunc i(a b c) {}\n";

    let found = facts_of(source, "function_declaration").unwrap();

    assert_eq!(found.return_type, None);
    assert_eq!(found.param_types, Some(vec!["b".into()]));
    assert_eq!(found.param_spans, Some(vec![span("b", 2, 9)]));
}

/// A parameter as `(name, place, start, type, variadic)`.
type Slot = (String, usize, (usize, usize), Option<String>, bool);

fn parameters_of(source: &str, kind: &str) -> Vec<Slot> {
    let tree = parse(source);
    declared_parameters(first(&tree, kind), source.as_bytes())
        .into_iter()
        .map(|found| {
            (
                found.name,
                found.index,
                (found.line, found.column),
                found.type_name,
                found.variadic,
            )
        })
        .collect()
}

#[test]
fn blank_and_unnamed_parameters_keep_their_place_without_a_node() {
    let source = "package p\n\nfunc A(_ int, a, _ string, int, b ...bool) {}\n";

    assert_eq!(
        parameters_of(source, "function_declaration"),
        [
            ("a".into(), 1, (3, 14), Some("string".into()), false),
            ("b".into(), 4, (3, 32), Some("...bool".into()), true),
        ]
    );
}

#[test]
fn a_variadic_parameter_without_a_name_holds_a_place() {
    let source = "package p\n\nfunc B(...int) {}\n\nfunc C(_ ...int, x int) {}\n";
    let tree = parse(source);
    let declarations: Vec<Node<'_>> = named_children(tree.root_node())
        .into_iter()
        .filter(|node| node.kind() == "function_declaration")
        .collect();

    assert!(declared_parameters(declarations[0], source.as_bytes()).is_empty());
    let second = declared_parameters(declarations[1], source.as_bytes());
    assert_eq!(second.len(), 1);
    assert_eq!((second[0].name.as_str(), second[0].index), ("x", 1));
}

#[test]
fn a_comment_between_parameters_takes_no_place() {
    let source = "package p\n\nfunc D(a /* c */ int, // d\n\tb int) {}\n";

    let found = parameters_of(source, "function_declaration");

    assert_eq!(
        found
            .iter()
            .map(|p| (p.0.as_str(), p.1))
            .collect::<Vec<_>>(),
        [("a", 0), ("b", 1)]
    );
}

#[test]
fn a_method_specs_and_a_receivers_parameters_leave_the_receiver_out() {
    let source = "package p\n\ntype I interface {\n\tM(a int, b ...string)\n}\n\n\
        func (t T) N(x, y int) {}\n";

    assert_eq!(
        parameters_of(source, "method_elem")
            .iter()
            .map(|p| (p.0.as_str(), p.1, p.3.as_deref()))
            .collect::<Vec<_>>(),
        [("a", 0, Some("int")), ("b", 1, Some("...string"))]
    );
    assert_eq!(
        parameters_of(source, "method_declaration")
            .iter()
            .map(|p| (p.0.as_str(), p.1))
            .collect::<Vec<_>>(),
        [("x", 0), ("y", 1)]
    );
}

/// A field as `(name, start, type, doc)`.
type Spelled = (String, (usize, usize), Option<String>, Option<String>);

fn fields_of(source: &str) -> Vec<DeclaredField> {
    let tree = parse(source);
    let siblings = SiblingIndex::default();
    declared_fields(first(&tree, "type_spec"), source.as_bytes(), &siblings)
}

#[test]
fn each_form_of_a_field_is_read_at_its_name() {
    let source = "package p\n\ntype S struct {\n\
        \t// A is documented.\n\tA int\n\
        \tB, C string // trailing\n\
        \t*io.Reader\n\tio.Writer\n\tG[int]\n\
        \tD []map[string]*Base `json:\"d\"`\n\
        \tA string\n}\n";

    let found: Vec<Spelled> = fields_of(source)
        .into_iter()
        .map(|field| {
            (
                field.name,
                (field.line, field.column),
                field.type_name,
                field.docstring,
            )
        })
        .collect();

    let field = |name: &str, at: (usize, usize), type_name: &str| {
        (name.to_owned(), at, Some(type_name.to_owned()), None)
    };
    assert_eq!(
        found,
        [
            (
                "A".to_owned(),
                (5, 1),
                Some("int".to_owned()),
                Some("A is documented.".to_owned())
            ),
            field("B", (6, 1), "string"),
            field("C", (6, 4), "string"),
            // An embedded field promotes under its bare type, at the type,
            // past a pointer's `*`.
            field("Reader", (7, 2), "io.Reader"),
            field("Writer", (8, 1), "io.Writer"),
            field("G[int]", (9, 1), "G[int]"),
            field("D", (10, 1), "[]map[string]*Base"),
            // A name declared twice is two fields.
            field("A", (11, 1), "string"),
        ]
    );
}

#[test]
fn only_a_struct_the_type_declares_directly_has_fields() {
    assert!(fields_of("package p\n\ntype P *struct{ x int }\n").is_empty());
    assert!(fields_of("package p\n\ntype I interface{ M() }\n").is_empty());
    assert!(fields_of("package p\n\ntype E struct{}\n").is_empty());
    let alias = {
        let source = "package p\n\ntype A = struct{ X, Y int }\n";
        let tree = parse(source);
        let siblings = SiblingIndex::default();
        declared_fields(first(&tree, "type_alias"), source.as_bytes(), &siblings)
    };
    assert_eq!(
        alias.iter().map(|f| f.name.as_str()).collect::<Vec<_>>(),
        ["X", "Y"]
    );
}

#[test]
fn an_import_map_keeps_each_names_first_place_and_last_binding() {
    let site = |line: usize| (line, 1, line, 10);
    let imports = vec![
        ("fmt".to_owned(), "fmt".to_owned(), site(1)),
        ("a".to_owned(), "proj.a".to_owned(), site(2)),
        (".strings".to_owned(), "strings".to_owned(), site(3)),
        ("fmt".to_owned(), "proj.fmt".to_owned(), site(4)),
        ("*x".to_owned(), "x".to_owned(), site(5)),
    ];

    let found = pending_imports("proj.m", imports);

    let entry = |full_name: &str, line: usize, alias: Option<&str>| PendingImport {
        module_qn: "proj.m".to_owned(),
        full_name: full_name.to_owned(),
        site: site(line),
        alias: alias.map(str::to_owned),
    };
    assert_eq!(
        found,
        [
            entry("proj.fmt", 4, Some("fmt")),
            entry("proj.a", 2, Some("a")),
            entry("strings", 3, None),
            entry("x", 5, None),
        ]
    );
}

#[test]
fn the_go_grammar_holds_none_of_the_other_languages_kinds() {
    let grammar = language();

    for kind in OTHER_LANGUAGES_KINDS {
        assert_eq!(grammar.id_for_node_kind(kind, true), 0, "{kind}");
    }
}

#[test]
fn the_names_are_each_listed_once() {
    let names: BTreeSet<&str> = NAMES.iter().map(|(name, _)| *name).collect();

    assert_eq!(names.len(), NAMES.len());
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

/// `files` written under `scratch`, in this order, then indexed on
/// `threads` threads with their rows and the members `groups` asks for.
fn indexed(
    scratch: &Scratch,
    threads: usize,
    files: &[(&str, &str)],
    groups: Groups,
) -> ProjectIndex {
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
    let module_paths = [ModulePath {
        module_path: "example.com/m".to_owned(),
        dotted: String::new(),
        anchor: scratch.0.clone(),
    }];
    let rules = rules();
    Engine::new(threads)
        .unwrap()
        .go_index_members(
            claims,
            &inputs,
            &module_paths,
            Vec::new(),
            Some(&rules),
            None,
            groups,
        )
        .unwrap()
}

const PACKAGE: [(&str, &str); 3] = [
    (
        "a/a.go",
        "package a\n\nimport (\n\t\"fmt\"\n\tb \"example.com/m/b\"\n)\n\n\
         type T struct {\n\tN int\n\tb.B\n}\n\n\
         func F(x int) T { return T{} }\n\n\
         func F(y string) {}\n\n\
         type I interface {\n\tM(k int) error\n}\n",
    ),
    (
        "a/m.go",
        "package a\n\nfunc (t *T) Get(k int, rest ...string) (int, error) { return 0, nil }\n",
    ),
    ("b/b.go", "package b\n\ntype B struct{}\n"),
];

fn spelled_facts(pending: &Pending) -> Vec<(Label, String, String, String)> {
    pending
        .type_facts
        .iter()
        .map(|fact| {
            (
                fact.label,
                fact.qualified_name.clone(),
                fact.module_qn.clone(),
                fact.path.clone(),
            )
        })
        .collect()
}

#[test]
fn the_fold_names_each_fact_and_member_as_it_named_its_definition() {
    let scratch = Scratch::new("go-facts-fold");
    let index = indexed(&scratch, 1, &PACKAGE, BOTH);
    let a = &index.go.containment["a/a.go"];
    let m = &index.go.containment["a/m.go"];

    // The second `F` took its line, as the registry named it.
    assert_eq!(
        spelled_facts(&a.pending),
        [
            (
                Label::Function,
                "proj.a.a.F".into(),
                "proj.a.a".into(),
                "a/a.go".into()
            ),
            (
                Label::Function,
                "proj.a.a.F@15".into(),
                "proj.a.a".into(),
                "a/a.go".into()
            ),
            (
                Label::Method,
                "proj.a.a.I.M".into(),
                "proj.a.a".into(),
                "a/a.go".into()
            ),
        ]
    );
    // A receiver method's, placed at stage 6 under the type of a sibling.
    assert_eq!(
        spelled_facts(&m.receivers),
        [(
            Label::Method,
            "proj.a.a.T.Get".into(),
            "proj.a.m".into(),
            "a/m.go".into()
        )]
    );
    assert!(m.pending.type_facts.is_empty());
    assert_eq!(
        m.receivers
            .parameter_types
            .iter()
            .map(|found| (found.qualified_name.as_str(), found.type_name.as_str()))
            .collect::<Vec<_>>(),
        [
            ("proj.a.a.T.Get.0", "int"),
            ("proj.a.a.T.Get.1", "...string")
        ]
    );
    assert_eq!(
        a.pending
            .field_types
            .iter()
            .map(|found| (found.qualified_name.as_str(), found.type_name.as_str()))
            .collect::<Vec<_>>(),
        [("proj.a.a.T.N", "int"), ("proj.a.a.T.B", "b.B")]
    );
    assert_eq!(
        a.pending
            .imports
            .iter()
            .map(|found| (found.full_name.as_str(), found.alias.as_deref()))
            .collect::<Vec<_>>(),
        [("fmt", Some("fmt")), ("proj.b", Some("b"))]
    );
}

#[test]
fn each_member_hangs_off_its_owner_and_a_parameter_carries_its_place() {
    let scratch = Scratch::new("go-facts-members");
    let index = indexed(&scratch, 1, &PACKAGE, BOTH);
    let inputs = RowInputs {
        root: &scratch.0,
        project_name: PROJECT,
        elements: &[],
        others: &[],
        case: None,
    };

    let rows = relationships(&index, &inputs, &["a/m.go".to_owned()]);

    let members: Vec<(String, &str, String, Option<Properties>)> = rows[0]
        .iter()
        .filter(|row| row.rel_type == HAS_PARAMETER || row.rel_type == HAS_FIELD)
        .map(|row| {
            (
                row.start.value.to_string_lossy().into_owned(),
                row.rel_type,
                row.end.value.to_string_lossy().into_owned(),
                row.properties.clone(),
            )
        })
        .collect();
    assert_eq!(
        members,
        [
            (
                "proj.a.a.T.Get".into(),
                HAS_PARAMETER,
                "proj.a.a.T.Get.0".into(),
                Some(vec![(INDEX, Value::Number(0))])
            ),
            (
                "proj.a.a.T.Get".into(),
                HAS_PARAMETER,
                "proj.a.a.T.Get.1".into(),
                Some(vec![(INDEX, Value::Number(1))])
            ),
        ]
    );
    let field_rows = relationships(&index, &inputs, &["a/a.go".to_owned()]);
    assert!(field_rows[0].iter().any(|row| row.rel_type == HAS_FIELD
        && row.start.label == "Class"
        && row.end.value == "proj.a.a.T.B"
        && row.properties.is_none()));
}

#[test]
fn without_their_groups_no_member_is_read_and_the_rest_is_the_same() {
    let scratch = Scratch::new("go-facts-groups");
    let with = indexed(&scratch, 1, &PACKAGE, BOTH);
    let without = indexed(&scratch, 1, &PACKAGE, Groups::default());

    for (path, contained) in &without.go.containment {
        assert!(contained.members.is_empty(), "{path}");
        assert!(contained.pending.parameter_types.is_empty());
        assert!(contained.pending.field_types.is_empty());
        let full = &with.go.containment[path];
        assert_eq!(contained.pending.type_facts, full.pending.type_facts);
        assert_eq!(contained.pending.imports, full.pending.imports);
        assert_eq!(contained.receivers.type_facts, full.receivers.type_facts);
        assert_eq!(contained.children, full.children);
    }
    assert_eq!(without.go.definition_rows, with.go.definition_rows);
    assert_eq!(without.registry, with.registry);
}

#[test]
fn the_facts_are_the_same_on_any_number_of_threads() {
    let scratch = Scratch::new("go-facts-threads");
    let one = indexed(&scratch, 1, &PACKAGE, BOTH);

    for threads in [2, 4, 0] {
        assert_eq!(
            indexed(&scratch, threads, &PACKAGE, BOTH).go.containment,
            one.go.containment
        );
    }
}

#[test]
fn module_constants_pair_values_and_share_group_documentation() {
    let source = r#"package options
// Limits.
const (
    Low Limit = iota
    High
    // Per operation.
    Read, _, Write = 1, 2, 3
)
const Long = "much longer"
func f() { const Local = 4 }
"#;
    let tree = parse(source);
    let rows = declared_constants(tree.root_node(), source.as_bytes(), 4);
    let names: Vec<_> = rows.iter().map(|r| r.name.as_str()).collect();
    assert_eq!(names, ["Low", "High", "Read", "Write", "Long"]);
    assert_eq!(rows[0].value.as_deref(), Some("iota"));
    assert_eq!(rows[1].value, None);
    assert_eq!(rows[1].type_name.as_deref(), Some("Limit"));
    assert_eq!(rows[1].docstring.as_deref(), Some("Limits."));
    assert_eq!(
        rows[2].docstring.as_deref(),
        Some("Limits.\n\nPer operation.")
    );
    assert_eq!(rows[3].value.as_deref(), Some("3"));
    assert_eq!(rows[4].value, None);
}
