//! The JS/TS engine's grammars, its read on the pool and the names its
//! extraction registers, on the corners of each rule. The expected values
//! are what pass 2 registers for the same sources;
//! `codebase_rag/tests/test_js_ts_engine_definition_props.py` compares the
//! two on every JS/TS source the tests write.

use std::fs;
use std::time::{Duration, Instant};

use tree_sitter::{Node, Tree};

use super::ancestry::Ancestry;
use super::extract::{
    body_captures, extract, object_member_marks, Captures, Extracted, FileWrites, Kind, Names,
};
use super::extras::{mark_exported, natural_qn, PrototypeLink};
use super::facts::Groups;
use super::loader::LocalBindings;
use super::parents::ParentRef;
use super::*;
use crate::engine::go::extract::{children, named_children};
use crate::engine::go::props::{Properties, Value, DOCSTRING, IS_EXPORTED, NAME};
use crate::engine::tests::Scratch;
use crate::trees::tests::rules;

const MODULE_QN: &str = "proj.m";
/// How many members, classes or statements a large generated file holds.
const MANY: usize = 50_000;
/// What reading one part of such a file may take on a debug build: far past
/// what it takes, and far short of a scan of the whole file per member,
/// class or statement, which takes half a minute or more.
const LARGE_FILE_BUDGET: Duration = Duration::from_secs(10);

fn parse(grammar: Grammar, source: &str) -> Tree {
    Parsers::default()
        .of(grammar)
        .unwrap()
        .parse(source.as_bytes(), None)
        .unwrap()
}

/// Everything the extraction reads of `source`.
fn extracted(grammar: Grammar, source: &str) -> Extracted {
    extracted_for(Groups::default(), grammar, source)
}

fn extracted_for(groups: Groups, grammar: Grammar, source: &str) -> Extracted {
    let tree = parse(grammar, source);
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
        "m.ts",
        MODULE_QN,
        &walk,
        Names::default(),
    )
}

/// Each row's label and qualified name, the Module's first.
fn read(grammar: Grammar, source: &str) -> Vec<NodeRow> {
    extracted(grammar, source).rows
}

fn names(grammar: Grammar, source: &str) -> Vec<(String, String)> {
    read(grammar, source)
        .into_iter()
        .map(|row| (row.label.to_owned(), row.qualified_name))
        .collect()
}

fn named(rows: &[(&str, &str)]) -> Vec<(String, String)> {
    let mut expected = vec![("Module".to_owned(), MODULE_QN.to_owned())];
    expected.extend(
        rows.iter()
            .map(|(label, qn)| ((*label).to_owned(), format!("{MODULE_QN}.{qn}"))),
    );
    expected
}

fn property<'r>(rows: &'r [NodeRow], qualified_name: &str, key: &str) -> Option<&'r Value> {
    rows.iter()
        .find(|row| row.qualified_name == format!("{MODULE_QN}.{qualified_name}"))?
        .properties
        .iter()
        .find(|(name, _)| *name == key)
        .map(|(_, value)| value)
}

// ---------------------------------------------------------------- grammars

/// The grammars a table's names belong to, and those they must be absent
/// from.
fn tables() -> Vec<(&'static [&'static str], Vec<Grammar>, bool)> {
    use Grammar::{JavaScript, Tsx, TypeScript};
    vec![
        (syntax::NODE_KINDS, vec![JavaScript, TypeScript, Tsx], true),
        (syntax::TYPESCRIPT_NODE_KINDS, vec![TypeScript, Tsx], true),
        (syntax::JSX_NODE_KINDS, vec![JavaScript, Tsx], true),
        (syntax::JAVASCRIPT_ONLY_NODE_KINDS, vec![JavaScript], true),
        (syntax::TYPESCRIPT_ONLY_NODE_KINDS, vec![TypeScript], true),
        (syntax::TOKENS, vec![JavaScript, TypeScript, Tsx], false),
        (syntax::TYPESCRIPT_TOKENS, vec![TypeScript, Tsx], false),
    ]
}

#[test]
fn every_node_kind_and_token_is_in_exactly_its_grammars() {
    for (names, holders, named) in tables() {
        assert!(!names.is_empty());
        for grammar in Grammar::ALL {
            let language = grammar.language();
            for name in names {
                let found = language.id_for_node_kind(name, named) != 0;
                assert_eq!(found, holders.contains(&grammar), "{name} in {grammar:?}");
            }
        }
    }
}

#[test]
fn every_field_is_in_exactly_its_grammars() {
    use Grammar::{JavaScript, Tsx, TypeScript};
    let tables = [
        (syntax::FIELDS, vec![JavaScript, TypeScript, Tsx]),
        (syntax::TYPESCRIPT_FIELDS, vec![TypeScript, Tsx]),
        (syntax::JSX_FIELDS, vec![JavaScript, Tsx]),
    ];
    for (names, holders) in tables {
        for grammar in Grammar::ALL {
            let language = grammar.language();
            for name in names {
                let found = language.field_id_for_name(name).is_some();
                assert_eq!(found, holders.contains(&grammar), "{name} in {grammar:?}");
            }
        }
    }
}

#[test]
fn a_name_no_grammar_has_is_not_found() {
    for grammar in Grammar::ALL {
        assert_eq!(
            grammar
                .language()
                .id_for_node_kind("function_definition", true),
            0
        );
        assert!(grammar.language().field_id_for_name("receiver").is_none());
    }
}

#[test]
fn each_language_names_its_grammar() {
    for grammar in Grammar::ALL {
        assert_eq!(Grammar::of(grammar.name()), Some(grammar));
        assert_eq!(
            crate::grammars::grammar(grammar.name()).map(|found| found.language()),
            Some(grammar.language())
        );
    }
    assert_eq!(Grammar::of("python"), None);
    assert!(!Grammar::JavaScript.is_typescript());
    assert!(Grammar::Tsx.is_typescript());
}

#[test]
fn tsx_reads_jsx_and_typescript_reads_a_bare_generic_arrow() {
    let jsx = "const a = <div>{x}</div>;\n";
    let generic = "const f = <T>(x: T) => x;\n";
    assert!(!parse(Grammar::Tsx, jsx).root_node().has_error());
    assert!(parse(Grammar::TypeScript, jsx).root_node().has_error());
    assert!(!parse(Grammar::TypeScript, generic).root_node().has_error());
}

// --------------------------------------------------------------- the read

const SOURCES: [(&str, &str, &[u8]); 6] = [
    (
        "a.ts",
        "typescript",
        b"export function f(a: number): void {}\nclass C { m() {} }\n",
    ),
    (
        "b.js",
        "javascript",
        b"const g = () => 1;\nmodule.exports = { g };\n",
    ),
    (
        "c.tsx",
        "tsx",
        b"export const App = () => <div onClick={() => go()} />;\n",
    ),
    ("d.ts", "typescript", b"function broken( {\n"),
    (
        "e.js",
        "javascript",
        b"/** caf\xc3\xa9 \xff */\nfunction f() {}\n",
    ),
    ("f.ts", "typescript", b""),
];

fn claims(scratch: &Scratch, copies: usize) -> Vec<Claim> {
    let mut claims = Vec::new();
    for copy in 0..copies {
        for (name, language, source) in SOURCES {
            let path = format!("c{copy:02}/{name}");
            fs::create_dir_all(scratch.0.join(format!("c{copy:02}"))).unwrap();
            fs::write(scratch.0.join(&path), source).unwrap();
            let module_qn = format!("proj.c{copy:02}.{}", &name[..1]);
            claims.push(Claim {
                path,
                language: language.to_owned(),
                module_qn,
            });
        }
    }
    claims
}

#[test]
fn files_are_read_on_the_pool_as_one_thread_reads_them() {
    let scratch = Scratch::new("js-ts-read");
    let claims = claims(&scratch, 4);
    let trees = rules();
    let walk = WalkRules {
        trees: &trees,
        interface: None,
        groups: Default::default(),
    };
    let one = Engine::new(1)
        .unwrap()
        .js_ts_read(&scratch.0, &claims, &walk);
    assert_eq!(one.len(), claims.len());
    assert!(one.iter().all(Option::is_some));
    for threads in [2, 3, 8, 0] {
        assert_eq!(
            Engine::new(threads)
                .unwrap()
                .js_ts_read(&scratch.0, &claims, &walk),
            one
        );
    }
    for (claim, file) in claims.iter().zip(&one) {
        let file = file.as_ref().unwrap();
        let bytes = fs::read(scratch.0.join(&claim.path)).unwrap();
        assert_eq!(file.path, claim.path);
        assert_eq!(file.digest, crate::engine::md5_bytes(&bytes));
        assert_eq!(file.rows[0].qualified_name, claim.module_qn);
    }
}

#[test]
fn a_file_it_cannot_read_or_whose_language_is_not_the_familys_reads_as_none() {
    let scratch = Scratch::new("js-ts-unread");
    fs::write(scratch.0.join("a.py"), b"def f(): pass\n").unwrap();
    let claims = [
        Claim {
            path: "absent.ts".to_owned(),
            language: "typescript".to_owned(),
            module_qn: "proj.absent".to_owned(),
        },
        Claim {
            path: "a.py".to_owned(),
            language: "python".to_owned(),
            module_qn: "proj.a".to_owned(),
        },
        Claim {
            path: String::new(),
            language: "javascript".to_owned(),
            module_qn: "proj".to_owned(),
        },
    ];
    let trees = rules();
    let walk = WalkRules {
        trees: &trees,
        interface: None,
        groups: Default::default(),
    };
    let read = Engine::new(2)
        .unwrap()
        .js_ts_read(&scratch.0, &claims, &walk);
    assert_eq!(read, vec![None, None, None]);
}

// ---------------------------------------------------------- the extraction

#[test]
fn functions_register_before_classes_and_members_after_their_class() {
    let source = "class A { m() {} }\nfunction f() {}\nconst g = () => 1;\n";
    assert_eq!(
        names(Grammar::TypeScript, source),
        named(&[
            ("Function", "f"),
            ("Function", "g"),
            ("Class", "A"),
            ("Method", "A.m"),
        ])
    );
}

#[test]
fn a_function_with_no_name_waits_for_the_later_passes() {
    // Registered at the end of the file, by its position, once no named
    // pass claimed it. With no semicolon the default export is the callee
    // of the call on the next line.
    let source = "setTimeout(() => 1);\nexport default function () {}\n(function () {})();\nexports.f = () => 2;\n(() => 3)();\n";
    assert_eq!(
        names(Grammar::JavaScript, source),
        named(&[
            ("Function", "f"),
            ("Function", "anonymous_0_11"),
            ("Function", "iife_direct_1_15"),
            ("Function", "anonymous_2_1"),
            ("Function", "iife_arrow_4_1"),
        ])
    );
}

#[test]
fn a_function_a_field_of_no_name_holds_is_no_member() {
    assert_eq!(
        names(
            Grammar::TypeScript,
            "class A { a = 1;  = () => 1;  = function () {}; b = () => 2; }\n"
        ),
        named(&[("Class", "A"), ("Method", "A.b")])
    );
}

#[test]
fn a_declaration_is_named_by_the_fqn_walk_and_an_arrow_by_its_ancestors() {
    let source = concat!(
        "function outer() {\n",
        "  const arrow = () => { function deep() {} };\n",
        "  class Inner { m() { const z = () => 1; } }\n",
        "}\n",
        "const o = { meth() { function nb() {} } };\n",
    );
    assert_eq!(
        names(Grammar::JavaScript, source),
        named(&[
            ("Function", "outer"),
            ("Function", "outer.arrow"),
            ("Function", "outer.arrow.deep"),
            ("Function", "outer.Inner.m.z"),
            ("Function", "meth"),
            ("Function", "meth.nb"),
            ("Class", "outer.Inner"),
            ("Method", "outer.Inner.m"),
        ])
    );
}

#[test]
fn a_second_definition_takes_its_line_and_a_same_line_one_its_column() {
    let source = "function f() {} function f() {}\nfunction f() {}\n";
    assert_eq!(
        names(Grammar::JavaScript, source),
        named(&[("Function", "f"), ("Function", "f@1"), ("Function", "f@2"),])
    );
}

#[test]
fn a_type_and_a_value_of_one_name_both_keep_it() {
    let source =
        "class C {}\ninterface C {}\ntype T = 1;\nfunction T() {}\nenum E {}\nnamespace E {}\n";
    assert_eq!(
        names(Grammar::TypeScript, source),
        named(&[
            ("Function", "T"),
            ("Class", "C"),
            ("Interface", "C"),
            ("Type", "T"),
            ("Enum", "E"),
            ("Class", "E@6"),
        ])
    );
}

#[test]
fn overloads_fold_into_their_implementation_and_a_member_signature_registers_once() {
    let source = concat!(
        "function f(a: string): void;\nfunction f(a: number): void;\nfunction f(a: any) {}\n",
        "declare function g(): void;\ndeclare function g(a: number): void;\n",
        "interface I { m(): void; m(a: number): void; }\n",
        "abstract class A { abstract n(): void; abstract n(a: number): void; }\n",
    );
    assert_eq!(
        names(Grammar::TypeScript, source),
        named(&[
            ("Function", "f"),
            ("Function", "g"),
            ("Interface", "I"),
            ("Method", "I.m"),
            ("Class", "A"),
            ("Method", "A.n"),
        ])
    );
}

#[test]
fn a_namespace_is_a_class_and_its_functions_are_its_members() {
    let source =
        "namespace N { export function f() {} export const a = () => 1; class C { m() {} } }\n";
    assert_eq!(
        names(Grammar::TypeScript, source),
        named(&[
            ("Class", "N"),
            ("Method", "N.f"),
            ("Method", "N.a"),
            ("Class", "N.C"),
            ("Method", "N.C.m"),
        ])
    );
}

#[test]
fn a_class_expression_takes_its_binding_the_default_export_or_its_place() {
    let source =
        "const X = class { k() {} };\nexport default class { run() {} }\nfoo(class { q() {} });\n";
    assert_eq!(
        names(Grammar::JavaScript, source),
        named(&[
            ("Class", "X"),
            ("Method", "X.k"),
            ("Class", "default"),
            ("Method", "default.run"),
            ("Class", "anonymous_2_4"),
            ("Method", "anonymous_2_4.q"),
        ])
    );
}

#[test]
fn an_object_member_and_a_body_scoped_name_are_marked() {
    let source = "const api = { fetch() {} };\nlet re = { r() {} };\nre = 1;\nsetTimeout(function cb() {});\n";
    let rows = read(Grammar::JavaScript, source);
    assert_eq!(
        property(&rows, "fetch", props::OBJECT_BINDING),
        Some(&Value::Text(format!("{MODULE_QN}.api")))
    );
    assert_eq!(
        property(&rows, "fetch", props::IS_OBJECT_MEMBER),
        Some(&Value::Bool(true))
    );
    assert_eq!(
        property(&rows, "r", props::IS_OBJECT_MEMBER),
        Some(&Value::Bool(true))
    );
    assert_eq!(property(&rows, "r", props::OBJECT_BINDING), None);
    assert_eq!(
        property(&rows, "cb", props::IS_BODY_SCOPED_NAME),
        Some(&Value::Bool(true))
    );
}

#[test]
fn an_object_member_a_later_key_spread_or_computed_key_may_replace_has_no_binding() {
    let source = concat!(
        "const a = { a1() {}, a2() {}, a1: 1, a3() {} };\n",
        "const b = { b1() {}, ...rest, b2() {} };\n",
        "const c = { c1() {}, [k]: 1, c2() {} };\n",
        "const d = { d1() {}, d2() {}, 'd1': 2 };\n",
    );
    let rows = read(Grammar::JavaScript, source);
    let binding = |qn: &str| property(&rows, qn, props::OBJECT_BINDING).cloned();
    let held = |object: &str| Some(Value::Text(format!("{MODULE_QN}.{object}")));
    assert_eq!(binding("a1"), None);
    assert_eq!(binding("a2"), held("a"));
    assert_eq!(binding("a3"), held("a"));
    assert_eq!(binding("b1"), None);
    assert_eq!(binding("b2"), held("b"));
    assert_eq!(binding("c1"), None);
    assert_eq!(binding("c2"), held("c"));
    assert_eq!(binding("d1"), None);
    assert_eq!(binding("d2"), held("d"));
}

#[test]
fn a_definition_is_exported_by_each_of_the_export_forms() {
    let source = concat!(
        "export function a() {}\nfunction b() {}\nfunction c() {}\n",
        "class D { private p() {} #q() {} r() {} }\nexport { b, D };\n",
    );
    let rows = read(Grammar::TypeScript, source);
    let exported = |qn: &str| property(&rows, qn, IS_EXPORTED).cloned();
    assert_eq!(exported("a"), Some(Value::Bool(true)));
    assert_eq!(exported("b"), Some(Value::Bool(true)));
    assert_eq!(exported("c"), Some(Value::Bool(false)));
    assert_eq!(exported("D.p"), Some(Value::Bool(false)));
    assert_eq!(exported("D.#q"), Some(Value::Bool(false)));
    assert_eq!(exported("D.r"), Some(Value::Bool(true)));
}

#[test]
fn a_script_exports_what_it_declares_at_module_level_and_a_module_does_not() {
    let script = read(Grammar::JavaScript, "function f() { function g() {} }\n");
    assert_eq!(
        property(&script, "f", IS_EXPORTED),
        Some(&Value::Bool(true))
    );
    assert_eq!(
        property(&script, "f.g", IS_EXPORTED),
        Some(&Value::Bool(false))
    );
    let module = read(
        Grammar::JavaScript,
        "function f() {}\nconst x = require('x');\n",
    );
    assert_eq!(
        property(&module, "f", IS_EXPORTED),
        Some(&Value::Bool(false))
    );
    let commonjs = read(Grammar::JavaScript, "module.exports = class { m() {} };\n");
    assert_eq!(
        property(&commonjs, "anonymous_0_17.m", IS_EXPORTED),
        Some(&Value::Bool(true))
    );
}

#[test]
fn a_computed_member_keeps_its_dots_in_its_name() {
    let rows = read(
        Grammar::JavaScript,
        "const o = { [Symbol.iterator]() {} };\n",
    );
    assert_eq!(
        property(&rows, "[Symbol.iterator]", NAME),
        Some(&Value::Text("[Symbol.iterator]".to_owned()))
    );
}

#[test]
fn the_registrations_name_as_register_unique_qn_does() {
    let mut names = Names::default();
    assert_eq!(names.register("m.f", 1, 0, Kind::Function), "m.f");
    assert_eq!(names.register("m.f", 3, 0, Kind::Function), "m.f@3");
    assert_eq!(names.register("m.f", 3, 4, Kind::Function), "m.f@3_4");
    assert_eq!(names.register("m.f", 3, 0, Kind::Function), "m.f@3");
    assert_eq!(names.register("m.f", 5, 0, Kind::Type), "m.f");
    assert_eq!(names.register("m.f", 6, 0, Kind::Interface), "m.f@6");
    assert_eq!(names.register("m.I", 1, 0, Kind::Interface), "m.I");
    assert_eq!(names.register("m.I", 2, 0, Kind::Class), "m.I");
    assert_eq!(names.register("m.I", 3, 0, Kind::Enum), "m.I@3");
}

#[test]
fn the_captures_are_the_queries_in_start_and_end_order() {
    let source = "interface I { m(): void }\ntype T = { n(): void };\nclass A { abstract a(): void; o(): void; }\n";
    let tree = parse(Grammar::TypeScript, source);
    let captures = Captures::of(tree.root_node(), Grammar::TypeScript);
    let kinds: Vec<&str> = captures.functions.iter().map(|node| node.kind()).collect();
    assert_eq!(kinds, ["method_signature", "abstract_method_signature"]);
    let classes: Vec<&str> = captures.classes.iter().map(|node| node.kind()).collect();
    assert_eq!(
        classes,
        [
            "interface_declaration",
            "type_alias_declaration",
            "class_declaration"
        ]
    );
    let javascript = parse(Grammar::JavaScript, "class A { m() { return () => 1; } }\n");
    let captures = Captures::of(javascript.root_node(), Grammar::JavaScript);
    let kinds: Vec<&str> = captures.functions.iter().map(|node| node.kind()).collect();
    assert_eq!(kinds, ["method_definition", "arrow_function"]);
}

// ------------------------------------------------------- the module extras

#[test]
fn the_module_extras_register_after_the_classes_in_pythons_order() {
    let source = concat!(
        "class A {}\n",
        "const api = { get: function () {}, put: () => 1 };\n",
        "exports.run = function () {};\n",
        "obj.handler = () => 1;\n",
        "Ctor.prototype.go = function () {};\n",
        "setTimeout(() => 1);\n",
    );
    assert_eq!(
        names(Grammar::JavaScript, source),
        named(&[
            ("Class", "A"),
            ("Function", "get"),
            ("Function", "run"),
            ("Function", "put"),
            ("Function", "handler"),
            ("Function", "Ctor.go"),
            ("Function", "anonymous_5_11"),
        ])
    );
    let rows = read(Grammar::JavaScript, source);
    assert_eq!(
        property(&rows, "get", props::OBJECT_BINDING),
        Some(&Value::Text(format!("{MODULE_QN}.api")))
    );
    assert_eq!(
        property(&rows, "run", IS_EXPORTED),
        Some(&Value::Bool(true))
    );
    assert_eq!(property(&rows, "handler", props::IS_OBJECT_MEMBER), None);
}

#[test]
fn object_members_and_assigned_functions_take_the_scopes_around_them_and_the_first_claim() {
    let source = concat!(
        "const api = {\n",
        "  get: function () {},\n",
        "  put: () => 1,\n",
        "  nested: { deep: function () {}, arrow: () => 2 },\n",
        "};\n",
        "function outer() {\n",
        "  const inner = { run: function () {}, go: () => 3 };\n",
        "  api.handler = () => 4;\n",
        "  api.worker = function () {};\n",
        "  api.named = function given() {};\n",
        "  { api.blocked = () => 5; }\n",
        "  function again() { x.y = () => 1; }\n",
        "  return { k: () => { z.w = () => 1; } };\n",
        "}\n",
        "class K {\n",
        "  field = { q: function () {} };\n",
        "  m() {\n",
        "    return { built: function () {}, made: () => 6 };\n",
        "  }\n",
        "  n() { this.cb = () => 7; }\n",
        "}\n",
        "const holder = () => { api.inArrow = () => 8; };\n",
        "obj.a.b = function () {};\n",
        "Ctor.prototype.m = () => 9;\n",
        "exports.e = () => 10;\n",
        "module.exports.f = function () {};\n",
        "outer.handler = () => 11;\n",
        "api.handler = () => 12;\n",
    );
    // A span the export pass named `e` already is not named again (no
    // `e@25`), a named function is known by the member it is stored under
    // (`named`, not `given`), a class field's object member is no one's, and
    // a prototype arrow is flushed by its place.
    assert_eq!(
        names(Grammar::JavaScript, source),
        named(&[
            ("Function", "outer"),
            ("Function", "outer.named"),
            ("Function", "outer.again"),
            ("Function", "holder"),
            ("Class", "K"),
            ("Method", "K.m"),
            ("Method", "K.n"),
            ("Function", "get"),
            ("Function", "deep"),
            ("Function", "outer.run"),
            ("Function", "K.m.built"),
            ("Function", "e"),
            ("Function", "f"),
            ("Function", "put"),
            ("Function", "arrow"),
            ("Function", "outer.go"),
            ("Function", "outer.k"),
            ("Function", "K.m.made"),
            ("Function", "outer.handler"),
            ("Function", "outer.blocked"),
            ("Function", "outer.again.y"),
            ("Function", "outer.k.w"),
            ("Function", "K.n.cb"),
            ("Function", "holder.inArrow"),
            ("Function", "handler"),
            ("Function", "handler@28"),
            ("Function", "outer.worker"),
            ("Function", "b"),
            ("Function", "anonymous_23_19"),
        ])
    );
    let rows = read(Grammar::JavaScript, source);
    for (member, binding) in [
        ("get", Some("api")),
        ("deep", None),
        ("outer.run", Some("outer.inner")),
        ("K.m.built", None),
        ("put", Some("api")),
        ("outer.go", Some("outer.inner")),
        ("outer.k", None),
    ] {
        assert_eq!(
            property(&rows, member, props::IS_OBJECT_MEMBER),
            Some(&Value::Bool(true)),
            "{member}"
        );
        assert_eq!(
            property(&rows, member, props::OBJECT_BINDING),
            binding
                .map(|binding| Value::Text(format!("{MODULE_QN}.{binding}")))
                .as_ref(),
            "{member}"
        );
    }
    for assigned in ["outer.handler", "outer.k.w", "handler@28", "outer.named"] {
        assert_eq!(property(&rows, assigned, props::IS_OBJECT_MEMBER), None);
    }
    let namespaced = concat!(
        "namespace N {\n",
        "  export const h = () => 1;\n",
        "  obj.z = () => 2;\n",
        "  const o = { p: function () {}, r: () => 3 };\n",
        "}\n",
        "export const top = () => 4;\n",
        "top.extra = () => 5;\n",
    );
    assert_eq!(
        names(Grammar::TypeScript, namespaced),
        named(&[
            ("Function", "top"),
            ("Class", "N"),
            ("Method", "N.h"),
            ("Function", "N.p"),
            ("Function", "N.r"),
            ("Function", "N.z"),
            ("Function", "extra"),
        ])
    );
}

#[test]
fn a_direct_export_marks_its_function_exported_and_an_invoked_one_runs_at_load() {
    let exported = extracted(Grammar::JavaScript, "module.exports = function f() {};\n");
    assert_eq!(
        property(&exported.rows, "f", IS_EXPORTED),
        Some(&Value::Bool(true))
    );
    assert_eq!(
        exported.extras.direct_export,
        Some(format!("{MODULE_QN}.f"))
    );
    let invoked = extracted(
        Grammar::JavaScript,
        "module.exports = (function () { return 1; })();\n",
    );
    assert_eq!(invoked.extras.direct_export, None);
    assert_eq!(
        invoked.extras.load_calls,
        vec![("Function", format!("{MODULE_QN}.iife_func_0_18"))]
    );
}

#[test]
fn two_direct_exports_mark_both_exported_and_export_the_last() {
    let source = "module.exports = function Base() {};\nmodule.exports = function Current() {};\n";
    let found = extracted(Grammar::JavaScript, source);
    for name in ["Base", "Current"] {
        assert_eq!(
            property(&found.rows, name, IS_EXPORTED),
            Some(&Value::Bool(true))
        );
    }
    assert_eq!(
        found.extras.direct_export,
        Some(format!("{MODULE_QN}.Current"))
    );
    // Both were registered not exported, as the rows no longer say.
    let mut unexported: Vec<String> = found.extras.registered_unexported.into_iter().collect();
    unexported.sort();
    assert_eq!(
        unexported,
        [format!("{MODULE_QN}.Base"), format!("{MODULE_QN}.Current")]
    );
}

#[test]
fn the_default_export_names_what_it_exports_when_that_is_registered() {
    let default_of = |source: &str| extracted(Grammar::TypeScript, source).extras.default_export;
    assert_eq!(
        default_of("export default function () {}\n"),
        Some(format!("{MODULE_QN}.anonymous_0_15"))
    );
    assert_eq!(
        default_of("function helper() {}\nexport { helper as default };\n"),
        Some(format!("{MODULE_QN}.helper"))
    );
    assert_eq!(
        default_of("export default (helper as Fn);\nfunction helper() {}\n"),
        Some(format!("{MODULE_QN}.helper"))
    );
    assert_eq!(default_of("export default missing;\n"), None);
    assert_eq!(default_of("export { x as default } from './x';\n"), None);
}

#[test]
fn a_prototype_link_names_both_constructors_in_the_module() {
    let source = "function A() {}\nfunction B() {}\nB.prototype = Object.create(A.prototype);\n";
    assert_eq!(
        extracted(Grammar::JavaScript, source)
            .extras
            .prototype_links,
        vec![PrototypeLink {
            child: format!("{MODULE_QN}.B"),
            written: "A".to_owned(),
            site: (3, 28, 3, 29),
            util: None,
        }]
    );
}

#[test]
fn a_prototype_made_with_property_descriptors_links_its_first_argument() {
    // `Object.create`'s second argument holds property descriptors.
    let links = |source: &str| -> Vec<(String, String)> {
        extracted(Grammar::JavaScript, source)
            .extras
            .prototype_links
            .into_iter()
            .map(|link| (link.child, link.written))
            .collect()
    };
    let link = |child: &str, base: &str| (format!("{MODULE_QN}.{child}"), base.to_owned());
    assert_eq!(
        links("B.prototype = Object.create(A.prototype, O.prototype);\n"),
        [link("B", "A")]
    );
    assert_eq!(
        links("B.prototype = Object.create(A.prototype);\n"),
        [link("B", "A")]
    );
    assert_eq!(
        links(concat!(
            "B.prototype = Object.create(A.prototype, O.prototype, P.prototype);\n",
            "D.prototype = Object.create(C.prototype);\n",
        )),
        [link("B", "A"), link("D", "C")]
    );
}

#[test]
fn a_class_reads_its_parents_as_written_and_a_twin_appends() {
    let source = concat!(
        "interface Box extends Base<T>, ns.Other {}\n",
        "class Box extends Mixed(One, Two(Three)) implements I, J<K> {}\n",
    );
    let classes = extracted(Grammar::TypeScript, source).classes;
    let written = |parents: &[ParentRef]| {
        parents
            .iter()
            .map(|parent| parent.written.clone())
            .collect::<Vec<_>>()
    };
    assert_eq!(classes.len(), 2);
    assert!(!classes[0].append);
    assert_eq!(written(&classes[0].extends), ["Base", "ns.Other"]);
    // TypeScript's extends clause reads a mixin call's arguments as
    // JavaScript's extends does.
    assert!(classes[1].append);
    assert_eq!(written(&classes[1].extends), ["One", "Three"]);
    assert_eq!(written(&classes[1].implements), ["I", "J"]);
    let javascript = extracted(
        Grammar::JavaScript,
        "class C extends mix(One, two(Three)) {}\n",
    )
    .classes;
    assert_eq!(written(&javascript[0].extends), ["One", "Three"]);
}

#[test]
fn natural_qn_strips_only_a_trailing_marker() {
    assert_eq!(natural_qn("p.m.f@12"), "p.m.f");
    assert_eq!(natural_qn("p.m.f@12_4"), "p.m.f");
    assert_eq!(natural_qn("p.m@3.f"), "p.m@3.f");
    assert_eq!(natural_qn("p.m.f_4"), "p.m.f_4");
    assert_eq!(natural_qn("p.m.@event"), "p.m.@event");
    assert_eq!(natural_qn("p.m.@event@7"), "p.m.@event");
    assert_eq!(natural_qn("f@1@2"), "f@1");
}

#[test]
fn a_statement_matched_by_one_alternative_is_captured_once() {
    // The cursor's capture walk yields `require(...)` once per alternative
    // of the query; py-tree-sitter holds a node once under each name.
    let source = "require('./setup');\nawait import('./lazy');\nfoo();\n";
    let tree = parse(Grammar::JavaScript, source);
    let captures = super::queries::Captures::of(
        super::queries::Pass::CallStatement,
        Grammar::JavaScript,
        tree.root_node(),
        source.as_bytes(),
    );
    let rows: Vec<usize> = captures
        .get("statement")
        .iter()
        .map(|node| node.start_position().row)
        .collect();
    assert_eq!(rows, [0, 1, 2]);
}

// ------------------------------------------------------------- large files

/// `read`'s answer, which must come within `LARGE_FILE_BUDGET`.
fn timed<R>(read: impl FnOnce() -> R) -> R {
    let started = Instant::now();
    let found = read();
    let elapsed = started.elapsed();
    assert!(elapsed < LARGE_FILE_BUDGET, "{elapsed:?}");
    found
}

/// `node` and its named descendants of `kind`, in preorder.
fn of_kind<'t>(node: Node<'t>, kind: &str) -> Vec<Node<'t>> {
    let mut found = Vec::new();
    let mut pending = vec![node];
    while let Some(here) = pending.pop() {
        if here.kind() == kind {
            found.push(here);
        }
        let mut next = named_children(here);
        next.reverse();
        pending.extend(next);
    }
    found
}

#[test]
fn an_object_of_many_members_is_read_once_for_what_overrides_them() {
    let members: String = (0..MANY).map(|k| format!("  m{k}() {{}},\n")).collect();
    let source = format!("const api = {{\n{members}}};\n");
    let tree = parse(Grammar::JavaScript, &source);
    let methods = of_kind(tree.root_node(), syntax::METHOD_DEFINITION);
    let mut writes = FileWrites::new(tree.root_node());

    let marks: Vec<Properties> = timed(|| {
        methods
            .iter()
            .enumerate()
            .map(|(k, method)| {
                let mut properties = Properties::new();
                object_member_marks(
                    *method,
                    &format!("{MODULE_QN}.m{k}"),
                    source.as_bytes(),
                    &mut writes,
                    &mut properties,
                );
                properties
            })
            .collect()
    });

    let binding = Value::Text(format!("{MODULE_QN}.api"));
    assert_eq!(marks.len(), MANY);
    assert!(marks
        .iter()
        .all(|marks| marks.contains(&(props::OBJECT_BINDING, binding.clone()))));
}

#[test]
fn each_of_many_classes_reads_only_the_captures_in_its_body() {
    let source: String = (0..MANY)
        .map(|k| format!("class C{k} {{ m() {{}} }}\n"))
        .collect();
    let tree = parse(Grammar::TypeScript, &source);
    let captures = Captures::of(tree.root_node(), Grammar::TypeScript);
    let bodies: Vec<Node<'_>> = captures
        .classes
        .iter()
        .filter_map(|class| class.child_by_field_name(syntax::FIELD_BODY))
        .collect();

    let members: Vec<Vec<usize>> = timed(|| {
        bodies
            .iter()
            .map(|body| {
                body_captures(*body, &captures.functions)
                    .map(|member| member.start_position().row)
                    .collect()
            })
            .collect()
    });

    assert_eq!(members.len(), MANY);
    assert!(members
        .iter()
        .enumerate()
        .all(|(row, found)| found == &[row]));
}

#[test]
fn the_overloads_of_many_namespaces_are_folded_block_by_block_in_one_pass() {
    // A generated declaration file: each namespace's second signature
    // folds into its first, and no namespace's into another's.
    let source: String = (0..MANY)
        .map(|k| format!("namespace N{k} {{\n  function f(): void;\n  function f(): void;\n}}\n"))
        .collect();
    let tree = parse(Grammar::TypeScript, &source);
    let captures = Captures::of(tree.root_node(), Grammar::TypeScript);

    let folded = timed(|| props::overloads::folded(&captures.functions, source.as_bytes()));

    let mut rows: Vec<usize> = captures
        .functions
        .iter()
        .filter(|node| folded.contains(&node.start_byte()))
        .map(|node| node.start_position().row)
        .collect();
    rows.sort_unstable();
    let second_signatures: Vec<usize> = (0..MANY).map(|k| 4 * k + 2).collect();
    assert_eq!(rows, second_signatures);
}

#[test]
fn many_re_exports_of_nothing_publish_none_of_the_module_s_imports() {
    // At the project's root `..` names no module the project holds. A
    // re-export passes on its source's export and binds no local name, so
    // one from no module publishes nothing, whatever the module imported
    // under the name before or after it (#4006).
    let source: String = (0..MANY)
        .map(|k| {
            let statement = format!("export {{ x as e{k} }} from '..';\n");
            if k % 1000 == 0 {
                format!("import {{ e{k} }} from './a';\n{statement}import {{ e{k} }} from './b';\n")
            } else {
                statement
            }
        })
        .collect();
    let tree = parse(Grammar::TypeScript, &source);
    let steps = imports::read(tree.root_node(), Grammar::TypeScript, source.as_bytes());
    let (statements, _) = tables::read(tree.root_node(), source.as_bytes());
    let target = |module_qn: &str| imports::Target {
        module_qn: module_qn.to_owned(),
        is_package: false,
        unresolved: false,
    };
    let (above, below, nothing) = (target("proj.a"), target("proj.b"), target(""));
    let resolve = |request: &imports::Request| match request.specifier.as_str() {
        "./a" => &above,
        "./b" => &below,
        _ => &nothing,
    };
    let mapping = imports::build(MODULE_QN, &steps, resolve).mapping;
    assert_eq!(mapping.len(), MANY / 1000);

    let table =
        timed(|| tables::export_table(MODULE_QN, &statements, None, &mapping, &[], resolve));

    assert_eq!(table, Vec::new());
}

#[test]
fn a_re_export_from_no_module_publishes_only_the_module_s_own_exports() {
    use tables::ExportKind::Local;
    // The barrel imports `B` as `A` for its own use, then re-exports the `A`
    // of a source that names no module: its table holds its own function
    // alone, not the import its map binds `A` to (#4006).
    for source in ["..", ""] {
        let barrel = format!(
            "import {{ B as A }} from './a';\nexport {{ A }} from '{source}';\n\n\
             export function own(): number {{\n  return A();\n}}\n"
        );

        let table = export_table(&barrel);

        assert_eq!(
            exports(&table),
            [("own", "proj.m.own", Local)],
            "{source:?}"
        );
    }
}

#[test]
fn many_direct_exports_find_their_rows_in_one_pass() {
    let mut rows: Vec<NodeRow> = (0..MANY)
        .map(|k| NodeRow::new("Function", &format!("{MODULE_QN}.f{k}"), Properties::new()))
        .collect();
    rows.push(NodeRow::new(
        "Function",
        &format!("{MODULE_QN}.f0"),
        Properties::new(),
    ));
    let exported: Vec<(&'static str, String)> = (0..MANY)
        .rev()
        .map(|k| ("Function", format!("{MODULE_QN}.f{k}")))
        .collect();

    timed(|| mark_exported(&mut rows, &exported));

    let marked = |row: &NodeRow| row.properties.contains(&(IS_EXPORTED, Value::Bool(true)));
    assert!(!marked(&rows[0]));
    assert!(rows[1..].iter().all(marked));
}

#[test]
fn many_documented_functions_one_list_exports_are_read_in_one_pass() {
    // Each function's doc is found from its siblings, and whether the list
    // at the end names it from the module's exports: a scan of either per
    // function takes the square of their number.
    const FUNCTIONS: usize = 10_000;
    let names: Vec<String> = (0..FUNCTIONS).map(|k| format!("f{k}")).collect();
    let functions: String = names
        .iter()
        .map(|name| format!("/** Doc of {name}. */\nfunction {name}() {{}}\n"))
        .collect();
    let source = format!("{functions}export {{ {} }};\n", names.join(", "));

    let rows = timed(|| read(Grammar::TypeScript, &source));

    assert_eq!(rows.len(), FUNCTIONS + 1);
    for (row, name) in rows[1..].iter().zip(&names) {
        assert_eq!(row.qualified_name, format!("{MODULE_QN}.{name}"));
        let doc = Value::Text(format!("Doc of {name}."));
        assert!(row.properties.contains(&(DOCSTRING, doc)), "{name}");
        let exported = (IS_EXPORTED, Value::Bool(true));
        assert!(row.properties.contains(&exported), "{name}");
    }
}

#[test]
fn a_script_of_many_functions_is_told_from_a_module_in_one_pass() {
    // A script exports each function it declares, and whether a file is one
    // is told from all its statements: a look per function takes the square
    // of their number.
    const FUNCTIONS: usize = 10_000;
    let source: String = (0..FUNCTIONS)
        .map(|k| format!("function f{k}() {{}}\n"))
        .collect();

    let rows = timed(|| read(Grammar::JavaScript, &source));

    assert_eq!(rows.len(), FUNCTIONS + 1);
    let exported = (IS_EXPORTED, Value::Bool(true));
    assert!(rows[1..]
        .iter()
        .all(|row| row.properties.contains(&exported)));
}

/// Every node of `root`'s tree, the anonymous ones too.
fn every_node(root: Node<'_>) -> Vec<Node<'_>> {
    let mut found = Vec::new();
    let mut pending = vec![root];
    while let Some(here) = pending.pop() {
        found.push(here);
        pending.extend(children(here));
    }
    found
}

#[test]
fn the_ancestry_table_answers_each_parent_as_tree_sitter_does_without_a_descent() {
    let sources = [
        (
            Grammar::JavaScript,
            "const api = { get: function () {}, put: () => 1 };\n\
             function outer() { { api.h = () => (x as y); } }\n\
             class K { m() { return { a: () => 1 }; } }\n",
        ),
        (
            Grammar::TypeScript,
            "namespace N { export const h = (a: number): number => a!; }\n\
             export default class { f = <T,>(x: T) => x satisfies T; }\n",
        ),
        (
            Grammar::Tsx,
            "const C = () => <div>{items.map((i) => <b>{i}</b>)}</div>;\n",
        ),
        // What the parser recovers from an error is walked the same way.
        (
            Grammar::JavaScript,
            "function ( { a.b = () => ; }\nclass { m( }\n",
        ),
    ];
    for (grammar, source) in sources {
        let tree = parse(grammar, source);
        let ancestry = Ancestry::of(tree.root_node());
        for node in every_node(tree.root_node()) {
            assert_eq!(
                ancestry.parent(node).map(|parent| parent.id()),
                node.parent().map(|parent| parent.id()),
                "{} in {source:?}",
                node.kind()
            );
            // A node with children is every step of a walk out: its parent
            // comes from the table, never from a descent from the root.
            assert_eq!(
                ancestry.knows(node),
                node.child_count() > 0 && node.id() != tree.root_node().id(),
                "{} in {source:?}",
                node.kind()
            );
        }
    }
}

#[test]
fn a_member_assigned_in_each_of_many_nested_blocks_is_named_without_a_walk_from_the_root() {
    // Each block adds no part to a name, and each assignment's walk out
    // passes every block around it: a descent from the root per step cost
    // the file seconds on a release build.
    const DEPTH: usize = 800;
    let mut source: String = (0..DEPTH)
        .map(|k| format!("{{ api.handler{k} = () => 1;\n"))
        .collect();
    source.push_str(&"}".repeat(DEPTH));
    source.push('\n');

    let found = timed(|| names(Grammar::JavaScript, &source));

    let handlers: Vec<String> = (0..DEPTH).map(|k| format!("handler{k}")).collect();
    let expected: Vec<(&str, &str)> = handlers
        .iter()
        .map(|handler| ("Function", handler.as_str()))
        .collect();
    assert_eq!(found, named(&expected));
}

/// What `source` publishes as a CommonJS module, each name with the
/// binding it stands for, in the order published.
fn published(source: &str) -> Vec<(String, String)> {
    let tree = parse(Grammar::JavaScript, source);
    commonjs::published(tree.root_node(), source.as_bytes())
        .unwrap_or_default()
        .into_iter()
        .map(|published| (published.name, published.binding))
        .collect()
}

#[test]
fn a_published_name_keeps_its_first_place_and_its_last_value() {
    let entry = |name: &str, binding: &str| (name.to_owned(), binding.to_owned());
    let functions = "function a() {}\nfunction b() {}\nfunction c() {}\n";
    let again = format!("{functions}exports.a = a;\nexports.b = b;\nexports.a = c;\n");
    assert_eq!(published(&again), [entry("a", "c"), entry("b", "b")]);
    // An object the module cannot read empties what was published before.
    let emptied = format!(
        "{functions}exports.a = a;\nObject.assign(exports, {{ ...rest }});\n\
         exports.b = b;\nexports.a = c;\n"
    );
    assert_eq!(published(&emptied), [entry("b", "b"), entry("a", "c")]);
}

#[test]
fn an_object_of_many_names_is_published_in_one_pass() {
    let functions: String = (0..MANY)
        .map(|k| format!("function {}() {{}}\n", generated(k)))
        .collect();
    let object: String = (0..MANY).map(|k| format!("{}, ", generated(k))).collect();
    // The object as the exports, and assigned onto them.
    for publication in [
        format!("module.exports = {{ {object}}};\n"),
        format!("Object.assign(module.exports, {{ {object}}});\n"),
    ] {
        let source = format!("{functions}{publication}");
        let tree = parse(Grammar::JavaScript, &source);

        let published =
            timed(|| commonjs::published(tree.root_node(), source.as_bytes())).unwrap_or_default();

        assert_eq!(published.len(), MANY);
        assert!(published.iter().enumerate().all(|(k, published)| {
            published.name == generated(k) && published.binding == published.name
        }));
    }
}

/// The Symbol constants `source` mints, read as `grammar`.
fn symbols(grammar: Grammar, source: &str) -> Vec<String> {
    let tree = parse(grammar, source);
    tables::read(tree.root_node(), source.as_bytes()).1.minted
}

#[test]
fn a_value_is_installed_under_a_key_that_is_a_bare_name() {
    let source = concat!(
        "const held = { [a]: new A(), b: 1, ['c']: 2, [d.e]: 3, [/* why */ f]: 4 };\n",
        "function g() { held[h] = 1; held['i'] = 2; held[j]; held.k = 3; held[l] += 1; }\n",
        "class M { [n] = 1; static [a] = 2; o = 3; [p]() {} }\n",
        "q = 1;\n",
    );
    let tree = parse(Grammar::TypeScript, source);

    let (_, symbols) = tables::read(tree.root_node(), source.as_bytes());

    assert_eq!(symbols.installed, ["a", "f", "h", "n"]);
    assert_eq!(symbols.minted, [""; 0]);
}

#[test]
fn a_symbol_constant_is_a_mint_outside_every_function() {
    let source = concat!(
        "const a = Symbol('a');\n",
        "let b = Symbol.for('b'), plain = 1;\n",
        "{ const blocked = Symbol(); if (x) { var deeper = Symbol(); } }\n",
        "const keys = { key: Symbol(), nested: { inner: Symbol.for('i') }, other: 1 };\n",
        "class K { field = Symbol(); static kept = Symbol(); m() { const inMethod = Symbol(); } }\n",
        "function f() { const inFunction = Symbol(); return { inPair: Symbol() }; }\n",
        "const g = () => { const inArrow = Symbol(); };\n",
        "const h = function () { const inExpression = Symbol(); };\n",
        "function* gen() { const inGenerator = Symbol(); }\n",
        "const [destructured] = Symbol();\n",
        "const notMint = Symbol;\n",
        "const other = S();\n",
        "const viaMember = global.Symbol();\n",
    );
    assert_eq!(
        symbols(Grammar::TypeScript, source),
        ["a", "b", "blocked", "deeper", "field", "inner", "kept", "key"]
    );
}

#[test]
fn many_symbols_minted_deep_in_nested_blocks_are_read_in_one_pass() {
    // Each mint asks whether a function is around it; a walk out per mint,
    // each step a descent from the root, cost seconds at this depth.
    const DEPTH: usize = 1_000;
    const MINTS: usize = 1_000;
    let mints: String = (0..MINTS)
        .map(|k| format!("const k{k} = Symbol();\n"))
        .collect();
    let source = format!("{}{mints}{}\n", "{\n".repeat(DEPTH), "}".repeat(DEPTH));

    let found = timed(|| symbols(Grammar::JavaScript, &source));

    let mut expected: Vec<String> = (0..MINTS).map(|k| format!("k{k}")).collect();
    expected.sort();
    assert_eq!(found, expected);
}

/// The export table of `source` read as a TypeScript module, timed, each
/// specifier resolving to `proj.<specifier without ./>`, or to nothing when
/// it names no file of the project (`nowhere`).
fn export_table(source: &str) -> tables::Exports {
    export_table_of(Grammar::TypeScript, source)
}

/// `export_table` for a module of `grammar`, with what it publishes as a
/// CommonJS module.
fn export_table_of(grammar: Grammar, source: &str) -> tables::Exports {
    use super::imports::{Request, Target};
    let tree = parse(grammar, source);
    let (statements, _) = tables::read(tree.root_node(), source.as_bytes());
    let commonjs = commonjs::published(tree.root_node(), source.as_bytes());
    let read = super::imports::read(tree.root_node(), grammar, source.as_bytes());
    let targets: std::collections::HashMap<Request, Target> = read
        .iter()
        .filter_map(super::imports::Step::request)
        .chain(
            statements
                .iter()
                .filter_map(|statement| statement.request.as_ref()),
        )
        .map(|request| {
            let module_qn = match request.specifier.strip_prefix("./") {
                Some(file) => format!("proj.{file}"),
                None => String::new(),
            };
            let target = Target {
                module_qn,
                is_package: false,
                unresolved: false,
            };
            (request.clone(), target)
        })
        .collect();
    let imports = super::imports::build(MODULE_QN, &read, |request| &targets[request]);
    timed(|| {
        tables::export_table(
            MODULE_QN,
            &statements,
            commonjs.as_deref(),
            &imports.mapping,
            &imports.members,
            |request| &targets[request],
        )
    })
}

fn exports(table: &tables::Exports) -> Vec<(&str, &str, tables::ExportKind)> {
    table
        .iter()
        .map(|(name, export)| (name.as_str(), export.target.as_str(), export.kind))
        .collect()
}

#[test]
fn a_name_exported_again_keeps_its_first_place_and_its_last_target() {
    use tables::ExportKind::{Local, Reexport};
    let source = concat!(
        "function a() {}\nfunction b() {}\n",
        "export { a, b };\n",
        "export { x as a, y as c, z as a } from './n';\n",
    );
    let table = export_table(source);
    assert_eq!(
        exports(&table),
        [
            ("a", "proj.n.z", Reexport),
            ("b", "proj.m.b", Local),
            ("c", "proj.n.y", Reexport),
        ]
    );
}

#[test]
fn a_re_export_whose_source_names_no_module_publishes_nothing() {
    use tables::ExportKind::{Local, Reexport};
    let source = concat!(
        "import { x, y } from './a';\n",
        "export { x } from 'nowhere';\n",
        "export { y as z } from './b';\n",
        "export { x as w } from './a';\n",
        "const v = 1;\nexport { v };\n",
    );
    assert_eq!(
        exports(&export_table(source)),
        [
            ("z", "proj.b.y", Reexport),
            ("w", "proj.a.x", Reexport),
            ("v", "proj.m.v", Local),
        ]
    );
}

#[test]
fn an_export_assignment_publishes_the_whole_module_or_the_name_it_assigns() {
    use tables::ExportKind::{Local, Member, Namespace, Reexport};
    let object = concat!(
        "import Lib = require('./lib');\nclass Named {}\n",
        "export = { /* why */ default: Named, Lib } as const;\n",
    );
    assert_eq!(
        exports(&export_table(object)),
        [
            ("=", "proj.m", Namespace),
            ("default", "proj.m.Named", Local),
            ("Lib", "proj.lib.=", Reexport),
        ]
    );
    let name = "class Box {}\nexport = /* why */ (Box);\n";
    assert_eq!(exports(&export_table(name)), [("=", "proj.m.Box", Local)]);
    // A name a `require` was destructured into is passed on as a property.
    let passed = concat!(
        "const { default: picked } = require('./obj');\nconst obj = require('./obj');\n",
        "const { add } = obj;\nmodule.exports = { picked, obj, add };\n",
    );
    assert_eq!(
        exports(&export_table_of(Grammar::JavaScript, passed)),
        [
            ("picked", "proj.obj.default", Member),
            ("obj", "proj.obj", Reexport),
            // Its declaration is no `require`, so the walk reads the module's
            // own binding, which the import map holds.
            ("add", "proj.m.add", Local),
        ]
    );
}

/// The `k`th of many generated names: one length and one long prefix, as a
/// generator writes them, so telling two apart reads most of each.
fn generated(k: usize) -> String {
    format!("generated_export_{k:05}")
}

#[test]
fn a_module_of_many_exported_declarations_fills_its_table_in_one_pass() {
    let statements: String = (0..MANY)
        .map(|k| format!("export function {}() {{}}\n", generated(k)))
        .collect();
    let declarators: Vec<String> = (0..MANY)
        .map(|k| format!("{} = {k}", generated(k)))
        .collect();
    let statement = format!("export const {};\n", declarators.join(", "));
    // A statement per declaration, and one declaring them all, whose names
    // Python's stack yields last first.
    for (source, reversed) in [(statements, false), (statement, true)] {
        let table = export_table(&source);

        assert_eq!(table.len(), MANY);
        assert!(table.iter().enumerate().all(|(k, (name, export))| {
            *name == generated(if reversed { MANY - 1 - k } else { k })
                && export.target == format!("{MODULE_QN}.{name}")
                && export.kind == tables::ExportKind::Local
        }));
    }
}

#[test]
fn a_re_export_of_many_names_reads_its_specifiers_once() {
    let names: String = (0..MANY).map(|k| format!("{}, ", generated(k))).collect();
    // Resolved, each name is the source's; resolved to nothing, none is
    // published, though an earlier import bound each.
    let resolved = export_table(&format!("export {{ {names}}} from './api';\n"));
    let nowhere = export_table(&format!(
        "import {{ {names}}} from './lib';\nexport {{ {names}}} from 'nowhere';\n"
    ));

    assert_eq!(resolved.len(), MANY);
    assert!(resolved.iter().enumerate().all(|(k, (name, export))| {
        *name == generated(k)
            && export.target == format!("proj.api.{name}")
            && export.kind == tables::ExportKind::Reexport
    }));
    assert_eq!(nowhere, Vec::new());
}

#[test]
fn a_commonjs_module_publishing_many_imports_reads_its_map_once() {
    let requires: String = (0..MANY)
        .map(|k| format!("const {} = require('./m{k}');\n", generated(k)))
        .collect();
    let object: String = (0..MANY).map(|k| format!("{}, ", generated(k))).collect();
    let source = format!("{requires}module.exports = {{ {object}}};\n");

    let table = export_table_of(Grammar::JavaScript, &source);

    assert_eq!(table.len(), MANY);
    assert!(table.iter().enumerate().all(|(k, (name, export))| {
        *name == generated(k)
            && export.target == format!("proj.m{k}")
            && export.kind == tables::ExportKind::Reexport
    }));
}

/// Where each statement-level call to a loader named `loader` loads from,
/// timed.
fn loader_bases(source: &str, loader: impl Fn(&str) -> bool) -> Vec<Option<String>> {
    let tree = parse(Grammar::JavaScript, source);
    let callees: Vec<Node<'_>> = named_children(tree.root_node())
        .into_iter()
        .filter(|statement| statement.kind() == syntax::EXPRESSION_STATEMENT)
        .filter_map(|statement| statement.named_child(0))
        .filter_map(|call| call.child_by_field_name(syntax::FIELD_FUNCTION))
        .filter(|callee| callee.utf8_text(source.as_bytes()).is_ok_and(&loader))
        .collect();
    let mut bindings = LocalBindings::new(tree.root_node(), source.as_bytes());
    timed(|| {
        callees
            .iter()
            .map(|callee| bindings.loader_base(*callee))
            .collect()
    })
}

#[test]
fn many_requires_of_one_loader_read_its_declaration_once() {
    let header = concat!(
        "import { createRequire } from 'node:module';\n",
        "const require = createRequire(new URL('../lib/a.js', import.meta.url));\n",
    );
    let source = format!("{header}{}", "require('./x');\n".repeat(MANY));

    let bases = loader_bases(&source, |callee| callee == "require");

    assert_eq!(bases.len(), MANY);
    assert!(bases.iter().all(|base| base.as_deref() == Some("../lib")));
}

#[test]
fn many_loaders_read_the_modules_declarations_once() {
    // A quarter as many: the walks the first loader makes of the whole
    // module, twice as long per loader, are timed too.
    let many = MANY / 4;
    let loaders: String = (0..many)
        .map(|k| format!("const r{k} = createRequire(import.meta.dirname);\nr{k}('./x');\n"))
        .collect();
    let source = format!("import {{ createRequire }} from 'node:module';\n{loaders}");

    let bases = loader_bases(&source, |callee| callee.starts_with('r'));

    assert_eq!(bases.len(), many);
    assert!(bases.iter().all(|base| base.as_deref() == Some("..")));
}

#[test]
fn a_loader_a_namespace_or_a_static_block_declares_hides_none_outside_it() {
    let base = |source: &str, specifier: &str| {
        let tree = parse(Grammar::TypeScript, source);
        let call = format!("require('{specifier}')");
        let start = source.find(&call).unwrap();
        let callee = tree
            .root_node()
            .descendant_for_byte_range(start, start + "require".len())
            .unwrap();
        LocalBindings::new(tree.root_node(), source.as_bytes()).loader_base(callee)
    };
    for source in [
        "namespace N { var require = customLoader; require('./inner'); }\n\
         module M { var require = customLoader; }\ndeclare var require: any;\n\
         require('./outer');\n",
        "function outer() {\n  class C { static { var require = fake; require('./inner'); } }\n\
         \x20 require('./outer');\n}\n",
    ] {
        assert_eq!(base(source, "./inner"), None, "{source}");
        assert_eq!(base(source, "./outer").as_deref(), Some("."), "{source}");
    }
}

// ------------------------------------------------------------- the imports

fn steps(grammar: Grammar, source: &str) -> Vec<super::imports::Step> {
    let tree = parse(grammar, source);
    super::imports::read(tree.root_node(), grammar, source.as_bytes())
}

/// The tables a file's steps build when each specifier resolves to
/// `proj.<specifier without ./>`, a package when it has no `./`.
fn import_tables(grammar: Grammar, source: &str) -> super::imports::Imports {
    use super::imports::{build, Request, Target};
    let read = steps(grammar, source);
    let targets: std::collections::HashMap<Request, Target> = read
        .iter()
        .filter_map(super::imports::Step::request)
        .map(|request| {
            let relative = request.specifier.starts_with("./");
            let target = Target {
                module_qn: format!("proj.{}", request.specifier.trim_start_matches("./")),
                is_package: !relative,
                unresolved: relative && request.specifier.contains("missing"),
            };
            (request.clone(), target)
        })
        .collect();
    build(MODULE_QN, &read, |request| &targets[request])
}

#[test]
fn every_import_form_binds_what_the_import_processor_binds() {
    let source = concat!(
        "import d, { a, b as c } from './m';\n",
        "import * as ns from 'pkg';\n",
        "import './side';\n",
        "const fs = require('fs');\n",
        "const { x, y: z } = require('./r');\n",
        "export * from './all';\n",
        "export { p as q } from './p';\n",
        "export * as math from './math';\n",
        "const { pad } = ns;\n",
        "import gone from './missing';\n",
        "export default './missing-value';\n",
    );
    let found = import_tables(Grammar::TypeScript, source);
    let mapping: Vec<(&str, &str)> = found
        .mapping
        .iter()
        .map(|(local, target)| (local.as_str(), target.as_str()))
        .collect();
    assert_eq!(
        mapping,
        [
            ("d", "proj.m.default"),
            ("a", "proj.m.a"),
            ("c", "proj.m.b"),
            ("ns", "proj.pkg"),
            ("fs", "proj.fs"),
            ("x", "proj.r.x"),
            ("z", "proj.r.y"),
            ("*proj.all", "proj.all"),
            ("q", "proj.p.p"),
            ("gone", "proj.missing.default"),
            ("pad", "proj.pkg.pad"),
        ]
    );
    let named = |name: &str| Some(name.to_owned());
    let unbound = |site, alias, imported| super::imports::ImportSite {
        site,
        alias,
        imported,
    };
    assert_eq!(
        found.unbound,
        [
            ("proj.side".to_owned(), unbound((3, 0, 3, 16), None, None)),
            (
                "proj.math".to_owned(),
                unbound((8, 0, 8, 31), named("math"), named("*"))
            ),
        ]
    );
    assert_eq!(found.package, ["fs", "ns", "pad"]);
    assert_eq!(found.unresolved, ["./missing"]);
    let star = found
        .sites
        .iter()
        .find(|(local, _)| local == "*proj.all")
        .map(|(_, site)| site.clone());
    assert_eq!(
        star,
        Some(super::imports::ImportSite {
            site: (6, 0, 6, 22),
            alias: None,
            imported: Some("*".to_owned()),
        })
    );
}

#[test]
fn a_require_the_module_binds_loads_from_where_create_require_points() {
    use super::imports::Step;
    let specifiers = |source: &str| -> Vec<String> {
        steps(Grammar::JavaScript, source)
            .into_iter()
            .filter_map(|step| match step {
                Step::SideEffect { request, .. } => Some(request.specifier),
                _ => None,
            })
            .collect()
    };
    let made = concat!(
        "import { createRequire } from 'node:module';\n",
        "const require = createRequire(new URL('../plugins/entry.js', import.meta.url));\n",
        "require('./setup');\n",
    );
    assert_eq!(specifiers(made), ["../plugins/./setup"]);
    let own = "const { createRequire: make } = require('module');\nconst load = make(__filename);\nload('./a');\nrequire('./b');\n";
    assert_eq!(specifiers(own), ["./b"]);
    let parameter = "function run(require) { require('./c'); }\nrequire('./d');\n";
    assert_eq!(specifiers(parameter), ["./d"]);
    let dirname = "import m from 'module';\nconst require = m.createRequire(import.meta.dirname);\nrequire('./e');\n";
    assert_eq!(specifiers(dirname), [".././e"]);
}

#[test]
fn an_import_assignment_binds_what_the_module_assigns() {
    let source = "import Box = require('./box');\nimport b from './box';\n";
    let requires: Vec<bool> = steps(Grammar::TypeScript, source)
        .iter()
        .filter_map(super::imports::Step::request)
        .map(|request| request.require)
        .collect();
    assert_eq!(requires, [true, false]);
    let found = import_tables(Grammar::TypeScript, source);
    let bound = |local: &str, target: &str| (local.to_owned(), target.to_owned());
    assert_eq!(
        found.mapping,
        [bound("Box", "proj.box.="), bound("b", "proj.box.default")]
    );
    let imported: Vec<Option<&str>> = found
        .sites
        .iter()
        .map(|(_, site)| site.imported.as_deref())
        .collect();
    assert_eq!(imported, [Some("="), Some("default")]);
}

#[test]
fn a_local_destructured_from_a_modules_object_is_a_member_until_it_is_bound_again() {
    let members = |source: &str| import_tables(Grammar::JavaScript, source).members;
    let source = concat!(
        "const { a, b: c } = require('./m');\n",
        "const whole = require('./m');\n",
        "import * as ns from './m';\n",
        "import def, { named } from './m';\n",
        "const { d } = whole;\nconst { e } = ns;\nconst { f } = a;\n",
        "const { g } = named;\nconst { h } = def;\n",
    );
    // Out of a whole module or of such a property; out of an ES import,
    // which names an export, no.
    assert_eq!(members(source), ["a", "c", "d", "e", "f"]);
    let rebound = "var { a, b } = require('./m');\nvar a = require('./n');\n\
                   import { b } from './n';\n";
    assert_eq!(members(rebound), [""; 0]);
}

#[test]
fn a_declaration_binds_only_what_a_loader_requires() {
    use super::imports::Step;
    let specifiers = |source: &str| -> Vec<String> {
        steps(Grammar::JavaScript, source)
            .into_iter()
            .filter_map(|step| match step {
                Step::Require { request, .. } => Some(request.specifier),
                _ => None,
            })
            .collect()
    };
    let parameter =
        "function f(require) { const real = require('./real'); }\nconst own = require('./own');\n";
    assert_eq!(specifiers(parameter), ["./own"]);
    let helper =
        "function g() {\n  function require(x) { return x; }\n  const made = require('./made');\n}\n";
    assert_eq!(specifiers(helper), [""; 0]);
    let made = concat!(
        "import { createRequire } from 'node:module';\n",
        "const require = createRequire(new URL('../plugins/entry.js', import.meta.url));\n",
        "const setup = require('./setup');\n",
        "const fs = require('fs');\n",
    );
    assert_eq!(specifiers(made), ["../plugins/./setup", "fs"]);
}

#[test]
fn an_aliased_scheme_is_one_no_external_scheme_names() {
    use super::imports::has_aliased_scheme;
    assert!(has_aliased_scheme("ext:alias/x.ts"));
    assert!(!has_aliased_scheme("node:fs"));
    assert!(!has_aliased_scheme("HTTPS://x"));
    assert!(!has_aliased_scheme("@scope/pkg"));
    assert!(!has_aliased_scheme("./a:b"));
    assert!(!has_aliased_scheme("1x:y"));
}

#[test]
fn a_class_in_a_function_s_body_registers_no_method_when_none_is_asked_for() {
    let source = "class Outer {\n  own() { class Local { dropped() {} } }\n\
        \x20 static Inner = class { kept() {} };\n}\n\
        const f = () => { class Local { dropped() {} } };\n";
    let groups = Groups {
        no_local_methods: true,
        ..Groups::default()
    };

    let methods: Vec<String> = extracted_for(groups, Grammar::TypeScript, source)
        .rows
        .into_iter()
        .filter(|row| row.label == "Method")
        .map(|row| row.qualified_name)
        .collect();

    assert_eq!(methods, ["proj.m.Outer.own", "proj.m.Outer.Inner.kept"]);
}
