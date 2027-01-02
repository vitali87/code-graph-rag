//! The type facts, parameters, fields and enum variants of small sources
//! (`facts`). The expected values are what Python's pass 2 queues and
//! writes for the same sources;
//! `codebase_rag/tests/test_js_ts_engine_definition_facts.py` compares the
//! two on every JS/TS source the tests write.

use std::collections::BTreeSet;
use std::time::{Duration, Instant};

use tree_sitter::Node;

use super::*;
use crate::engine::go::props::QUALIFIED_NAME;
use crate::engine::js_ts::extract::{extract, Extracted, Names};
use crate::engine::js_ts::imports::ImportSite;
use crate::engine::js_ts::{Grammar, Parsers, WalkRules};
use crate::engine::merge::Label;
use crate::trees::tests::rules;

const MODULE_QN: &str = "proj.m";
/// How many type parameters a generated function declares, and how many
/// times its return type names the last: a lookup of each use among them
/// one by one takes their product, minutes on a debug build.
const MANY: usize = 50_000;
/// What reading one large generated declaration may take on a debug build,
/// far past what it takes.
const BUDGET: Duration = Duration::from_secs(10);
const PATH: &str = "m.ts";
/// The longest value kept, in characters, by the sources' constants.
const LIMIT: usize = 12;
const ALL: Groups = Groups {
    parameters: true,
    fields: true,
    variants: true,
    constants: Some(LIMIT),
    no_local_methods: false,
};

/// Everything the extraction reads of `source`, asking for `groups`.
fn extracted(grammar: Grammar, source: &str, groups: Groups) -> Extracted {
    let tree = Parsers::default()
        .of(grammar)
        .unwrap()
        .parse(source.as_bytes(), None)
        .unwrap();
    let trees = rules();
    let walk = WalkRules {
        trees: &trees,
        interface: None,
        groups,
    };
    extract(
        tree.root_node(),
        source.as_bytes(),
        grammar,
        PATH,
        MODULE_QN,
        &walk,
        Names::default(),
    )
}

/// The first node of `kind` in `source`'s tree, read by `read`.
fn first_of<R>(grammar: Grammar, source: &str, kind: &str, read: impl Fn(Node<'_>) -> R) -> R {
    let tree = Parsers::default()
        .of(grammar)
        .unwrap()
        .parse(source.as_bytes(), None)
        .unwrap();
    let mut pending = vec![tree.root_node()];
    while let Some(node) = pending.pop() {
        if node.kind() == kind {
            return read(node);
        }
        pending.extend(named_children(node).into_iter().rev());
    }
    panic!("no {kind} in {source}")
}

fn span(text: &str, row: usize, column: usize) -> Option<Span> {
    Some(Span {
        text: text.to_owned(),
        row,
        column,
    })
}

fn texts(found: &[&str]) -> Vec<String> {
    found.iter().map(|text| (*text).to_owned()).collect()
}

/// A member row's property, by key.
fn property<'r>(member: &'r Member, key: &str) -> Option<&'r Value> {
    member
        .row
        .properties
        .iter()
        .find(|(found, _)| *found == key)
        .map(|(_, value)| value)
}

#[test]
fn an_annotation_blanks_what_declares_a_name_and_keeps_the_types_it_names() {
    let source = "function g<T, K extends keyof T>(x: T, o: { a: Item; [k: string]: T; \"q\": T }, f: (y: Item, ...z: T[]) => T, m: { [P in K as `get${P}`]: T[P] }, c: T extends Array<infer U> ? U : never, n: N.T, q: typeof T.x): asserts x is T {}\n";

    let facts = first_of(
        Grammar::TypeScript,
        source,
        "function_declaration",
        |node| type_facts(node, source.as_bytes()),
    )
    .unwrap();

    assert_eq!(facts.return_type.as_deref(), Some(": asserts x is T"));
    assert_eq!(facts.return_span, span(": asserts x is  ", 0, 208));
    assert_eq!(
        facts.param_types,
        Some(texts(&[
            "T",
            "{ a: Item; [k: string]: T; \"q\": T }",
            "(y: Item, ...z: T[]) => T",
            "{ [P in K as `get${P}`]: T[P] }",
            "T extends Array<infer U> ? U : never",
            "N.T",
            "typeof T.x",
        ]))
    );
    assert_eq!(
        facts.param_spans,
        Some(vec![
            span(":  ", 0, 34),
            span(": {  : Item; [ : string]:  ; \" \":   }", 0, 40),
            span(": ( : Item,     :  []) =>  ", 0, 80),
            span(": { [  in   as `   ${ }`]:  [ ] }", 0, 110),
            span(":   extends Array<infer  > ?   : never", 0, 146),
            span(": N.T", 0, 187),
            span(": typeof  . ", 0, 195),
        ])
    );
}

#[test]
fn an_unannotated_parameter_has_an_empty_type_and_no_span_and_no_list_queues_nothing() {
    let source = "function f(a, b) {}\nfunction g() {}\nconst h = x => x;\n";
    let found = extracted(Grammar::JavaScript, source, Groups::default());

    let names: Vec<(&str, Option<Vec<String>>)> = found
        .pending
        .type_facts
        .iter()
        .map(|fact| (fact.qualified_name.as_str(), fact.facts.param_types.clone()))
        .collect();

    // `g` declares no parameter and no return type; `h` no list at all.
    assert_eq!(names, vec![("proj.m.f", Some(texts(&["", ""])))]);
    let fact = &found.pending.type_facts[0];
    assert_eq!(fact.label, Label::Function);
    assert_eq!(fact.module_qn, MODULE_QN);
    assert_eq!(fact.path, PATH);
    assert_eq!(fact.facts.param_spans, Some(vec![None, None]));
    assert!(found.members.is_empty());
}

/// A parameter's row: its name, its type, whether it is variadic and
/// whether it has a default.
type Slot<'r> = (
    &'r str,
    Option<&'r Value>,
    Option<&'r Value>,
    Option<&'r Value>,
);

#[test]
fn each_parameter_takes_its_slot_and_a_pattern_or_this_takes_none_or_a_bare_one() {
    let source = "function f(this: Window, a, b = 1, {c}, [d], ...e, g: string = \"x\", h?: number) {}\nconst k = x => x;\nfunction n(...[o]: number[]) {}\n";
    let parameters = Groups {
        parameters: true,
        ..Groups::default()
    };
    let found = extracted(Grammar::TypeScript, source, parameters);

    let slots: Vec<Slot<'_>> = found
        .members
        .iter()
        .map(|member| {
            (
                member.row.qualified_name.as_str(),
                property(member, TYPE_NAME),
                property(member, IS_VARIADIC),
                property(member, HAS_DEFAULT),
            )
        })
        .collect();

    let text = |found: &str| Value::Text(found.to_owned());
    let (yes, no) = (Value::Bool(true), Value::Bool(false));
    assert_eq!(
        slots,
        vec![
            ("proj.m.f.0", None, Some(&no), Some(&no)),
            ("proj.m.f.1", None, Some(&no), Some(&yes)),
            ("proj.m.f.4", None, Some(&yes), Some(&no)),
            ("proj.m.f.5", Some(&text("string")), Some(&no), Some(&yes)),
            ("proj.m.f.6", Some(&text("number")), Some(&no), Some(&no)),
            ("proj.m.k.0", None, Some(&no), Some(&no)),
        ]
    );
    assert!(found.members.iter().all(|member| member.edge
        == Edge::Parameter(
            member
                .row
                .qualified_name
                .rsplit('.')
                .next()
                .unwrap()
                .parse()
                .unwrap()
        )));
    let typed: Vec<(&str, &str)> = found
        .pending
        .parameter_types
        .iter()
        .map(|pending| (pending.qualified_name.as_str(), pending.type_name.as_str()))
        .collect();
    assert_eq!(
        typed,
        vec![("proj.m.f.5", "string"), ("proj.m.f.6", "number")]
    );
}

#[test]
fn a_parameter_reads_its_name_and_its_start() {
    let source = "class C {\n  m(a: number, ...rest: string[]) {}\n}\n";
    let found = extracted(Grammar::TypeScript, source, ALL);

    let rest = found
        .members
        .iter()
        .find(|member| member.row.qualified_name == "proj.m.C.m.1")
        .unwrap();
    assert_eq!(rest.owner_label, "Method");
    assert_eq!(rest.owner_qn, "proj.m.C.m");
    assert_eq!(property(rest, NAME), Some(&Value::Text("rest".to_owned())));
    assert_eq!(property(rest, START_LINE), Some(&Value::Number(2)));
    assert_eq!(property(rest, START_COL), Some(&Value::Number(18)));
    assert_eq!(property(rest, INDEX), Some(&Value::Number(1)));
    assert_eq!(
        property(rest, TYPE_NAME),
        Some(&Value::Text("string[]".to_owned()))
    );
    assert_eq!(
        property(rest, QUALIFIED_NAME),
        Some(&Value::Text("proj.m.C.m.1".to_owned()))
    );
    assert_eq!(
        rest.edge.relationship(),
        (HAS_PARAMETER, Some(vec![(INDEX, Value::Number(1))]))
    );
}

/// Each field `(name, line, column, type, modifiers, static, docstring)`.
type FieldRow = (
    String,
    usize,
    usize,
    Option<String>,
    Vec<String>,
    bool,
    Option<String>,
);

fn fields_of(grammar: Grammar, source: &str) -> Vec<FieldRow> {
    first_of(grammar, source, "class_body", |body| {
        let class = body.parent().unwrap();
        declared_fields(
            class,
            grammar.is_typescript(),
            source.as_bytes(),
            &SiblingIndex::default(),
        )
        .into_iter()
        .map(|field| {
            (
                field.name,
                field.line,
                field.column,
                field.type_name,
                field.modifiers,
                field.is_static,
                field.docstring,
            )
        })
        .collect()
    })
}

fn field(
    name: &str,
    (line, column): (usize, usize),
    type_name: Option<&str>,
    modifiers: &[&str],
    is_static: bool,
    docstring: Option<&str>,
) -> FieldRow {
    (
        name.to_owned(),
        line,
        column,
        type_name.map(str::to_owned),
        texts(modifiers),
        is_static,
        docstring.map(str::to_owned),
    )
}

#[test]
fn a_typescript_class_declares_its_fields_and_its_constructors_parameter_properties() {
    let source = "abstract class Box<T> {\n  /** Doc of area. */\n  area = 1;\n  static count: number = 0;\n  private readonly secret: T;\n  declare label: string;\n  protected abstract size: number;\n  override name = \"b\";\n  #hidden = 2;\n  'quoted': string;\n  id: string; id = \"again\";\n  constructor(public w: number, private h = 2, readonly q?: string, plain: number, override o: T) {}\n  constructor(private second: number) {}\n  method(): void {}\n}\n";

    assert_eq!(
        fields_of(Grammar::TypeScript, source),
        vec![
            field("area", (3, 2), None, &[], false, Some("Doc of area.")),
            field("count", (4, 9), Some("number"), &["static"], true, None),
            field(
                "secret",
                (5, 19),
                Some("T"),
                &["private", "readonly"],
                false,
                None
            ),
            field("label", (6, 10), Some("string"), &["declare"], false, None),
            field(
                "size",
                (7, 21),
                Some("number"),
                &["protected", "abstract"],
                false,
                None
            ),
            // `override` is a node of its own on a field, not a keyword.
            field("name", (8, 11), None, &[], false, None),
            field("#hidden", (9, 2), None, &[], false, None),
            field("'quoted'", (10, 2), Some("string"), &[], false, None),
            field("id", (11, 2), Some("string"), &[], false, None),
            field("id", (11, 14), None, &[], false, None),
            field("w", (12, 21), Some("number"), &["public"], false, None),
            field("h", (12, 40), None, &["private"], false, None),
            field("q", (12, 56), Some("string"), &["readonly"], false, None),
            field(
                "second",
                (13, 22),
                Some("number"),
                &["private"],
                false,
                None
            ),
        ]
    );
}

#[test]
fn a_named_type_owns_the_functions_its_own_members_declare() {
    let source = concat!(
        "interface Hooks { open(): void; open(a: string): void; close?: /* late */ (() => void); size: number }\n",
        "type Both = Hooks & ({ run(): void; stop: () => void; inner: { deep(): void }; at: number });\n",
        "type Either = { left(): void } | { right(): void };\n",
    );
    let found = extracted(Grammar::TypeScript, source, ALL);

    let of = |label: &str| -> Vec<&str> {
        found
            .rows
            .iter()
            .filter(|row| row.label == label)
            .map(|row| row.qualified_name.as_str())
            .collect()
    };
    assert_eq!(
        of("Method"),
        [
            "proj.m.Hooks.open",
            "proj.m.Hooks.close",
            "proj.m.Both.run",
            "proj.m.Both.stop",
        ]
    );
    let fields: Vec<&str> = found
        .members
        .iter()
        .filter(|member| member.edge == Edge::Field)
        .map(|member| member.row.qualified_name.as_str())
        .collect();
    assert_eq!(fields, ["proj.m.Hooks.size"]);
}

#[test]
fn an_interface_declares_its_property_signatures() {
    let source = "interface Shape {\n  /** The area. */\n  area: number;\n  name?: string;\n  readonly id: string;\n  method(): void;\n}\n";
    let found = extracted(Grammar::TypeScript, source, ALL);

    let fields: Vec<(&str, &str, Option<&Value>)> = found
        .members
        .iter()
        .filter(|member| member.edge == Edge::Field)
        .map(|member| {
            (
                member.row.qualified_name.as_str(),
                member.owner_label,
                property(member, DOCSTRING),
            )
        })
        .collect();
    assert_eq!(
        fields,
        vec![
            (
                "proj.m.Shape.area",
                "Interface",
                Some(&Value::Text("The area.".to_owned()))
            ),
            ("proj.m.Shape.name", "Interface", None),
            ("proj.m.Shape.id", "Interface", None),
        ]
    );
    let typed: Vec<&str> = found
        .pending
        .field_types
        .iter()
        .map(|pending| pending.type_name.as_str())
        .collect();
    assert_eq!(typed, vec!["number", "string", "string"]);
}

#[test]
fn a_javascript_class_declares_its_fields_with_their_static_keyword() {
    let source = "class A {\n  /** Doc. */\n  x = 1;\n  static y;\n  #z = 3;\n  [\"w\"] = 4;\n  static #s;\n  m() {}\n}\n";

    assert_eq!(
        fields_of(Grammar::JavaScript, source),
        vec![
            field("x", (3, 2), None, &[], false, Some("Doc.")),
            field("y", (4, 9), None, &["static"], true, None),
            field("#z", (5, 2), None, &[], false, None),
            field("[\"w\"]", (6, 2), None, &[], false, None),
            field("#s", (7, 9), None, &["static"], true, None),
        ]
    );
}

/// Each variant `(name, line, column, value, docstring)`.
type VariantRow = (String, usize, usize, Option<String>, Option<String>);

fn variants_of(source: &str) -> Vec<VariantRow> {
    first_of(Grammar::TypeScript, source, "enum_declaration", |node| {
        declared_variants(node, source.as_bytes(), &SiblingIndex::default())
            .into_iter()
            .map(|variant| {
                (
                    variant.name,
                    variant.line,
                    variant.column,
                    variant.value,
                    variant.docstring,
                )
            })
            .collect()
    })
}

fn variant(
    name: &str,
    (line, column): (usize, usize),
    value: Option<&str>,
    docstring: Option<&str>,
) -> VariantRow {
    (
        name.to_owned(),
        line,
        column,
        value.map(str::to_owned),
        docstring.map(str::to_owned),
    )
}

#[test]
fn an_enum_declares_each_member_a_quoted_one_by_the_string_it_reads() {
    let source = "enum Color {\n  /** Red doc. */\n  Red,\n  Green = 3,\n  \"Blue-ish\" = \"b\",\n  'a\\u0062\\x63\\u{1F600}\\uD83D\\uDE00\\uD83D\\n\\q\\\nz' = 4,\n  Computed = Green * 2,\n  [\"x\"] = 5,\n  // not a doc\n  Last\n}\n";

    assert_eq!(
        variants_of(source),
        vec![
            variant("Red", (3, 2), None, Some("Red doc.")),
            variant("Green", (4, 2), Some("3"), None),
            variant("Blue-ish", (5, 2), Some("\"b\""), None),
            variant("abc\u{1F600}\u{1F600}\u{FFFD}\nqz", (6, 2), Some("4"), None),
            variant("Computed", (8, 2), Some("Green * 2"), None),
            variant("[\"x\"]", (9, 2), Some("5"), None),
            variant("Last", (11, 2), None, None),
        ]
    );
    // The first named node past `=`, a comment included, as Python reads it.
    assert_eq!(
        variants_of("const enum E { A = /* c */ 1, }\n"),
        vec![variant("A", (1, 15), Some("/* c */"), None)]
    );
}

#[test]
fn an_escape_past_unicode_reads_as_written_and_a_line_continuation_as_nothing() {
    let read = |escape: &str| {
        let mut units = Vec::new();
        escape_units(escape, &mut units);
        String::from_utf16_lossy(&units)
    };

    assert_eq!(read("\\u{110000}"), "\\u{110000}");
    assert_eq!(read("\\u{10FFFF}"), "\u{10FFFF}");
    assert_eq!(read("\\x41"), "A");
    assert_eq!(read("\\\r\n"), "");
    assert_eq!(read("\\\u{2028}"), "");
    assert_eq!(read("\\t"), "\t");
    assert_eq!(read("\\0"), "\0");
    assert_eq!(read("\\12"), "12");
    assert_eq!(read("\\'"), "'");
    assert_eq!(read("\\"), "");
}

#[test]
fn an_enums_members_are_its_variants_in_place_and_a_class_has_none() {
    let source = "enum E { A, B = 2 }\nclass C { x = 1; }\n";
    let found = extracted(Grammar::TypeScript, source, ALL);

    let rows: Vec<(&str, &str, Edge, Option<&Value>)> = found
        .members
        .iter()
        .map(|member| {
            (
                member.owner_label,
                member.row.qualified_name.as_str(),
                member.edge,
                property(member, VALUE),
            )
        })
        .collect();
    assert_eq!(
        rows,
        vec![
            ("Enum", "proj.m.E.A", Edge::Variant(0), None),
            (
                "Enum",
                "proj.m.E.B",
                Edge::Variant(1),
                Some(&Value::Text("2".to_owned()))
            ),
            ("Class", "proj.m.C.x", Edge::Field, None),
        ]
    );
    assert_eq!(
        Edge::Variant(1).relationship(),
        (HAS_VARIANT, Some(vec![(INDEX, Value::Number(1))]))
    );
    assert_eq!(Edge::Field.relationship(), (HAS_FIELD, None));
}

#[test]
fn the_members_follow_the_groups_and_the_type_facts_do_not() {
    let source = "export enum E { A }\nexport class C {\n  x: number = 1;\n  m(a: E): E { return a; }\n}\nexport function f(b: C) {}\nconst K = 1;\n";
    let all = extracted(Grammar::TypeScript, source, ALL);
    let none = extracted(Grammar::TypeScript, source, Groups::default());
    let only = |groups: Groups| {
        extracted(Grammar::TypeScript, source, groups)
            .members
            .into_iter()
            .map(|member| member.row.label)
            .collect::<BTreeSet<_>>()
    };

    assert_eq!(all.pending.type_facts, none.pending.type_facts);
    assert_eq!(all.rows, none.rows);
    assert_eq!(
        all.pending
            .type_facts
            .iter()
            .map(|fact| fact.qualified_name.as_str())
            .collect::<Vec<_>>(),
        // Functions first, then each class's members, as pass 2 queues them.
        vec!["proj.m.f", "proj.m.C.m"]
    );
    assert!(none.members.is_empty());
    assert!(none.pending.parameter_types.is_empty());
    assert!(none.pending.field_types.is_empty());
    assert_eq!(
        only(Groups {
            parameters: true,
            ..Groups::default()
        }),
        BTreeSet::from([PARAMETER])
    );
    assert_eq!(
        only(Groups {
            fields: true,
            ..Groups::default()
        }),
        BTreeSet::from([FIELD])
    );
    assert_eq!(
        only(Groups {
            variants: true,
            ..Groups::default()
        }),
        BTreeSet::from([ENUM_VARIANT])
    );
    assert_eq!(
        only(Groups {
            constants: Some(LIMIT),
            ..Groups::default()
        }),
        BTreeSet::from([CONSTANT])
    );
}

type ConstantRow = (
    String,
    (usize, usize),
    Option<String>,
    Option<String>,
    Option<String>,
);

fn constants_of(grammar: Grammar, source: &str) -> Vec<ConstantRow> {
    first_of(grammar, source, "program", |root| {
        declared_constants(root, source.as_bytes(), &SiblingIndex::default(), LIMIT)
            .into_iter()
            .map(|constant| {
                (
                    constant.name,
                    (constant.line, constant.column),
                    constant.type_name,
                    constant.value,
                    constant.docstring,
                )
            })
            .collect()
    })
}

fn constant(
    name: &str,
    place: (usize, usize),
    type_name: Option<&str>,
    value: Option<&str>,
    docstring: Option<&str>,
) -> ConstantRow {
    (
        name.to_owned(),
        place,
        type_name.map(str::to_owned),
        value.map(str::to_owned),
        docstring.map(str::to_owned),
    )
}

#[test]
fn a_const_at_the_modules_own_level_is_a_constant() {
    let source = "/** The cap. */\nexport const MAX: Limit = 3, MIN = 1;\nlet no = 1;\nvar never = 2;\nif (no) { const inner = 1; }\nfunction f() { const local = 1; }\nnamespace N { export const hidden = 1; }\ndeclare const API: string;\nexport declare const KEY: Box<string>;\nexport default MAX;\nconst add = (a) => a;\n";

    assert_eq!(
        constants_of(Grammar::TypeScript, source),
        vec![
            constant("MAX", (2, 13), Some("Limit"), Some("3"), Some("The cap.")),
            constant("MIN", (2, 29), None, Some("1"), Some("The cap.")),
            constant("API", (8, 14), Some("string"), None, None),
            constant("KEY", (9, 21), Some("Box<string>"), None, None),
            constant("add", (11, 6), None, Some("(a) => a"), None),
        ]
    );
}

#[test]
fn a_patterns_names_have_no_value_or_type_and_a_long_value_is_left_out() {
    let source = "const { a, b: [c = 1, ...d], ...e }: Whole = load();\nconst twelve = 'abcdefghij';\nconst more = 'abcdefghijk';\nconst wide = 'éééééééééé';\n";

    assert_eq!(
        constants_of(Grammar::TypeScript, source),
        vec![
            // A pattern is read from its last name back, as Python reads it.
            constant("e", (1, 32), None, None, None),
            constant("d", (1, 25), None, None, None),
            constant("c", (1, 15), None, None, None),
            constant("a", (1, 8), None, None, None),
            constant("twelve", (2, 6), None, Some("'abcdefghij'"), None),
            constant("more", (3, 6), None, None, None),
            constant("wide", (4, 6), None, Some("'éééééééééé'"), None),
        ]
    );
}

#[test]
fn a_name_bound_twice_is_one_constant_as_its_last_binding_has_it() {
    let source = "const A: T = 1;\nconst B = 2;\nconst A = 3;\nfunction f(x) {}\n";
    let found = extracted(Grammar::TypeScript, source, ALL);

    let rows: Vec<(&str, &str, Edge, Option<&Value>, Option<&Value>)> = found
        .members
        .iter()
        .map(|member| {
            (
                member.owner_label,
                member.row.qualified_name.as_str(),
                member.edge,
                property(member, VALUE),
                property(member, START_LINE),
            )
        })
        .collect();
    assert_eq!(
        rows,
        vec![
            (
                "Module",
                "proj.m.A",
                Edge::Constant,
                Some(&Value::Text("3".to_owned())),
                Some(&Value::Number(3))
            ),
            (
                "Module",
                "proj.m.B",
                Edge::Constant,
                Some(&Value::Text("2".to_owned())),
                Some(&Value::Number(2))
            ),
            (
                "Function",
                "proj.m.f.0",
                Edge::Parameter(0),
                None,
                Some(&Value::Number(4))
            ),
        ]
    );
    assert_eq!(Edge::Constant.relationship(), (DEFINES_CONSTANT, None));
}

#[test]
fn the_imports_are_the_maps_in_order_then_the_side_effects_then_the_fallbacks() {
    let site = |line: usize| ImportSite {
        site: (line, 0, line, 9),
        alias: Some(format!("n{line}")),
        imported: None,
    };
    let imports = Imports {
        mapping: vec![
            ("n1".to_owned(), "proj.a".to_owned()),
            ("n2".to_owned(), "proj.b.x".to_owned()),
        ],
        sites: vec![("n2".to_owned(), site(2)), ("n1".to_owned(), site(1))],
        unbound: vec![(
            "proj.c".to_owned(),
            ImportSite {
                site: (3, 0, 3, 12),
                alias: None,
                imported: None,
            },
        )],
        missing: vec!["proj.d".to_owned()],
        ..Imports::default()
    };

    assert_eq!(
        pending_imports(&imports),
        vec![
            PendingImport {
                full_name: "proj.a".to_owned(),
                site: Some(site(1)),
            },
            PendingImport {
                full_name: "proj.b.x".to_owned(),
                site: Some(site(2)),
            },
            PendingImport {
                full_name: "proj.c".to_owned(),
                site: Some(ImportSite {
                    site: (3, 0, 3, 12),
                    alias: None,
                    imported: None,
                }),
            },
            PendingImport {
                full_name: "proj.d".to_owned(),
                site: None,
            },
        ]
    );
}

#[test]
fn no_js_ts_grammar_holds_the_other_languages_kinds() {
    for grammar in Grammar::ALL {
        let language = grammar.language();
        for kind in OTHER_LANGUAGES_KINDS {
            assert_eq!(
                language.id_for_node_kind(kind, true),
                0,
                "{kind} in {grammar:?}"
            );
        }
    }
}

#[test]
fn the_names_are_each_listed_once() {
    let names: BTreeSet<&str> = NAMES.iter().map(|(name, _)| *name).collect();

    assert_eq!(names.len(), NAMES.len());
}

#[test]
fn each_use_of_one_of_many_type_parameters_is_found_by_its_name() {
    let params: Vec<String> = (0..MANY).map(|k| format!("T{k}")).collect();
    let last = &params[MANY - 1];
    let uses = vec![last.as_str(); MANY].join(", ");
    let source = format!("function f<{}>(): [{uses}] {{}}\n", params.join(", "));

    let started = Instant::now();
    let facts = first_of(
        Grammar::TypeScript,
        &source,
        "function_declaration",
        |node| type_facts(node, source.as_bytes()),
    )
    .unwrap();
    let elapsed = started.elapsed();

    assert!(elapsed < BUDGET, "{elapsed:?}");
    let masked = facts.return_span.unwrap().text;
    // Every use is blanked: what is left is the colon, brackets and commas.
    assert!(!masked.contains('T'));
    assert_eq!(masked.matches(',').count(), MANY - 1);
}

#[test]
fn a_type_parameter_of_a_class_the_parser_gave_up_on_is_no_class() {
    // The class is an error here: its `type_parameters` are in no field.
    let source = "class Gen<T> implements (Router<T> { add(p: string, h: T): U {} }\n\
                  export class Other { run() {} }\n";

    let found = extracted(Grammar::TypeScript, source, Groups::default());

    let facts = &found.pending.type_facts;
    let add = facts
        .iter()
        .find(|fact| fact.qualified_name == "proj.m.add")
        .unwrap();
    let spans = add.facts.param_spans.as_ref().unwrap();
    // The span of `h: T` is blank: `T` names nothing outside.
    let written: Vec<&str> = spans
        .iter()
        .flatten()
        .map(|span| span.text.trim_matches([':', ' ']))
        .collect();
    assert_eq!(written, ["string", ""]);
}
