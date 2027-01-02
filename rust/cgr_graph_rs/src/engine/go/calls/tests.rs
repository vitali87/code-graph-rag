//! The call pass on the resolution corners Go's call tests hold Python to,
//! from the files read through the index and the link to the rows:
//! method values, embedded promotion, generics, dot imports, the type
//! checker's exact and external sites, build variants, interface dispatch,
//! callable parameters, and the rule that a bare call never names a method
//! (#3783). `codebase_rag/tests/test_go_engine_calls.py` holds every row to
//! Python's on these shapes and on every Go snippet the tests write.

use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::path::{Path, PathBuf};

use super::view::{natural, SiteFacts};
use super::walk::{CALLS, REFERENCES};
use super::{CallInputs, Calls, Property, Row};
use crate::engine::go::imports::ModulePath;
use crate::engine::go::link::{link, Facts, Others};
use crate::engine::go::GO_LANGUAGE;
use crate::engine::ignore::IgnoreRules;
use crate::engine::merge::{Held, NamingInputs, NamingRules};
use crate::engine::string_calls::StringCalls;
use crate::engine::tests::Scratch;
use crate::engine::Engine;

const PROJECT: &str = "proj";
const MODULE_PATH: &str = "example.com/m";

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

/// `files` written under a fresh folder with a `go.mod`, indexed, linked
/// and their calls walked on `threads` threads, with the type checker's
/// `facts`.
fn calls_on(threads: usize, name: &str, files: &[(&str, &str)], facts: &SiteFacts) -> Calls {
    calls_with(threads, name, files, facts, &[], false, |_, _| {})
}

/// `calls_on`, listing each file's callers for the I/O group's walks when
/// `io`.
pub(super) fn calls_listing(
    threads: usize,
    name: &str,
    files: &[(&str, &str)],
    facts: &SiteFacts,
    io: bool,
) -> Calls {
    calls_with(threads, name, files, facts, &[], io, |_, _| {})
}

/// `calls_on`, with what other languages hold under the Go modules' names,
/// each `(qualified name, label)`, held as the run holds them.
fn calls_holding(
    threads: usize,
    name: &str,
    files: &[(&str, &str)],
    facts: &SiteFacts,
    held: &[(&str, &str)],
) -> Calls {
    calls_with(threads, name, files, facts, held, false, |_, _| {})
}

/// `calls_holding`, with `between` run on the root and the paths to walk
/// once the files are indexed and linked, before their calls are walked.
fn calls_after(
    threads: usize,
    name: &str,
    files: &[(&str, &str)],
    facts: &SiteFacts,
    held: &[(&str, &str)],
    between: impl FnOnce(&Path, &mut Vec<String>),
) -> Calls {
    calls_with(threads, name, files, facts, held, false, between)
}

/// `calls_after`, listing each file's callers when `io`.
fn calls_with(
    threads: usize,
    name: &str,
    files: &[(&str, &str)],
    facts: &SiteFacts,
    held: &[(&str, &str)],
    io: bool,
    between: impl FnOnce(&Path, &mut Vec<String>),
) -> Calls {
    let scratch = Scratch::new(name);
    for (rel, text) in files {
        let path = scratch.0.join(rel);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, text).unwrap();
    }
    fs::write(scratch.0.join("go.mod"), format!("module {MODULE_PATH}\n")).unwrap();
    let claims = files
        .iter()
        .enumerate()
        .map(|(at, (rel, _))| (at, (*rel).to_owned(), GO_LANGUAGE.to_owned()))
        .collect();
    let rules = IgnoreRules::new([""; 0], [""; 0]);
    let naming = naming();
    let root: PathBuf = scratch.0.clone();
    let inputs = NamingInputs {
        root: &root,
        project_name: PROJECT,
        rules: &rules,
        naming: &naming,
        dot_suffix: false,
    };
    let module_paths = [ModulePath {
        module_path: MODULE_PATH.to_owned(),
        dotted: String::new(),
        anchor: root.clone(),
    }];
    let engine = Engine::new(threads).unwrap();
    let holding = held
        .iter()
        .map(|(qualified_name, _)| Held {
            qualified_name: (*qualified_name).to_owned(),
            natural: (*qualified_name).to_owned(),
            line: 0,
            column: 0,
            origin: None,
        })
        .collect();
    let index = engine
        .go_index(claims, &inputs, &module_paths, holding)
        .unwrap();
    let others = Others::new(
        &index,
        held.iter()
            .map(|(qn, label)| ((*qn).to_owned(), (*label).to_owned()))
            .collect(),
    );
    let imports: HashMap<String, HashMap<String, String>> = index
        .imports
        .iter()
        .map(|(module_qn, pairs)| (module_qn.clone(), pairs.iter().cloned().collect()))
        .collect();
    let linked = link(&index, &root, PROJECT, &imports, &others, &Facts::default());
    let checked = BTreeSet::new();
    let call_inputs = CallInputs {
        index: &index,
        link: &linked,
        root: &root,
        project: PROJECT,
        imports: &imports,
        others: &others,
        facts,
        checked_files: &checked,
        strings: &StringCalls::default(),
        io,
    };
    let mut paths: Vec<String> = files.iter().map(|(rel, _)| (*rel).to_owned()).collect();
    between(&root, &mut paths);
    engine.go_calls(&call_inputs, &paths)
}

fn calls(name: &str, files: &[(&str, &str)]) -> Calls {
    calls_on(2, name, files, &SiteFacts::default())
}

fn rows(found: &Calls) -> Vec<&Row> {
    found
        .files
        .iter()
        .flat_map(|file| &file.rows)
        .chain(&found.flow_rows)
        .collect()
}

fn text(row: &Row, key: &str) -> Option<String> {
    row.properties
        .iter()
        .find(|(held, _)| *held == key)
        .map(|(_, value)| match value {
            Property::Text(text) => text.clone(),
            Property::Number(number) => number.to_string(),
            Property::Bool(flag) => flag.to_string(),
            Property::List(items) => items.join(","),
        })
}

/// Each row as `start -rel-> end [resolution]`.
fn edges(found: &Calls) -> Vec<String> {
    rows(found)
        .iter()
        .map(|row| {
            format!(
                "{} -{}-> {} [{}]",
                row.start.1,
                row.rel_type,
                row.end.1,
                text(row, "resolution").unwrap_or_default()
            )
        })
        .collect()
}

fn has(found: &Calls, edge: &str) -> bool {
    edges(found).iter().any(|held| held == edge)
}

#[test]
fn a_bare_call_in_a_method_names_the_package_function_never_the_method() {
    let found = calls(
        "bare_never_method",
        &[(
            "w.go",
            "package w\n\nfunc Close() {}\n\ntype T struct{}\n\nfunc (t T) Close() {}\n\n\
             func (t T) Run() {\n\tClose()\n}\n",
        )],
    );
    assert!(
        has(&found, "proj.w.T.Run -CALLS-> proj.w.Close [exact]"),
        "{:?}",
        edges(&found)
    );
    assert!(!edges(&found)
        .iter()
        .any(|edge| edge.contains("-CALLS-> proj.w.T.Close")));
}

#[test]
fn a_method_value_is_referenced_where_it_is_taken() {
    let found = calls(
        "method_value",
        &[(
            "v.go",
            "package v\n\ntype S struct{}\n\nfunc (s *S) Handle() {}\n\nfunc register(f func()) {}\n\n\
             func Wire() {\n\ts := &S{}\n\th := s.Handle\n\tregister(s.Handle)\n\t_ = h\n}\n",
        )],
    );
    assert!(
        has(&found, "proj.v.Wire -REFERENCES-> proj.v.S.Handle [exact]"),
        "{:?}",
        edges(&found)
    );
    assert!(has(&found, "proj.v.Wire -INSTANTIATES-> proj.v.S [exact]"));
}

#[test]
fn an_embedded_struct_promotes_its_methods_by_name_alone() {
    let found = calls(
        "embedded",
        &[(
            "e.go",
            "package e\n\ntype Inner struct{}\n\nfunc (i Inner) Ping() {}\n\n\
             type Outer struct {\n\tInner\n}\n\nfunc Use(o Outer) {\n\to.Ping()\n}\n",
        )],
    );
    // The embedded field identifies the promoted method exactly.
    assert!(
        has(&found, "proj.e.Use -CALLS-> proj.e.Inner.Ping [exact]"),
        "{:?}",
        edges(&found)
    );
}

#[test]
fn a_generic_receiver_binds_through_its_base_type() {
    let found = calls(
        "generics",
        &[(
            "g.go",
            "package g\n\ntype Box[T any] struct{ v T }\n\nfunc (b *Box[T]) Get() T { return b.v }\n\n\
             func NewBox[T any](v T) *Box[T] { return &Box[T]{v: v} }\n\n\
             func Use() int {\n\tvar b Box[int]\n\tb.Get()\n\treturn NewBox(1).Get()\n}\n",
        )],
    );
    assert!(
        has(&found, "proj.g.Use -CALLS-> proj.g.Box.Get [exact]"),
        "{:?}",
        edges(&found)
    );
    assert!(has(&found, "proj.g.Use -CALLS-> proj.g.NewBox [exact]"));
}

#[test]
fn a_dot_import_reaches_the_package_by_name() {
    let found = calls(
        "dot_import",
        &[
            ("util/u.go", "package util\n\nfunc Helper() {}\n"),
            (
                "main.go",
                "package main\n\nimport . \"example.com/m/util\"\n\nfunc main() {\n\tHelper()\n}\n",
            ),
        ],
    );
    assert!(
        has(&found, "proj.main.main -CALLS-> proj.util.u.Helper [exact]"),
        "{:?}",
        edges(&found)
    );
}

#[test]
fn a_dot_imported_name_is_not_another_packages() {
    let declares = |package: &str| {
        format!(
            "package {package}\n\ntype Box struct{{}}\n\nfunc (Box) Run() {{}}\n\nfunc Load() {{}}\n\nfunc Make() Box {{ return Box{{}} }}\n"
        )
    };
    let found = calls(
        "dot_import_same_names",
        &[
            ("a/a.go", &declares("a")),
            ("b/b.go", &declares("b")),
            (
                "main.go",
                "package main\n\nimport . \"example.com/m/b\"\n\nfunc param(x Box) {\n\tx.Run()\n}\n\nfunc local() {\n\tx := Box{}\n\tx.Run()\n}\n\nfunc plain() {\n\tLoad()\n}\n\nfunc own() Box {\n\treturn Box{}\n}\n\nfunc result() {\n\town().Run()\n}\n\nfunc made() {\n\tMake().Run()\n}\n",
            ),
        ],
    );
    for edge in [
        "proj.main.param -CALLS-> proj.b.b.Box.Run [exact]",
        "proj.main.local -CALLS-> proj.b.b.Box.Run [exact]",
        "proj.main.plain -CALLS-> proj.b.b.Load [exact]",
        "proj.main.result -CALLS-> proj.b.b.Box.Run [exact]",
        "proj.main.made -CALLS-> proj.b.b.Box.Run [exact]",
    ] {
        assert!(has(&found, edge), "{edge}: {:?}", edges(&found));
    }
    assert!(
        !edges(&found)
            .iter()
            .any(|edge| edge.starts_with("proj.main.") && edge.contains("proj.a.a.")),
        "{:?}",
        edges(&found)
    );
}

#[test]
fn an_external_test_dot_importing_its_package_reaches_it() {
    let store = "package store\n\ntype Box struct{}\n\nfunc (Box) Run() {}\n\nfunc Load() {}\n";
    let found = calls(
        "dot_import_external_test",
        &[
            ("a/store.go", store),
            ("store/store.go", store),
            (
                "store/store_test.go",
                "package store_test\n\nimport . \"example.com/m/store\"\n\nfunc check(x Box) {\n\tx.Run()\n\tLoad()\n}\n",
            ),
        ],
    );
    for edge in [
        "proj.store.store_test.check -CALLS-> proj.store.store.Box.Run [exact]",
        "proj.store.store_test.check -CALLS-> proj.store.store.Load [exact]",
    ] {
        assert!(has(&found, edge), "{edge}: {:?}", edges(&found));
    }
}

#[test]
fn the_files_own_package_comes_before_a_dot_import() {
    let found = calls(
        "dot_import_own_package",
        &[
            (
                "b/b.go",
                "package b\n\ntype Other struct{}\n\nfunc (Other) Run() {}\n",
            ),
            (
                "box.go",
                "package main\n\ntype Box struct{}\n\nfunc (Box) Run() {}\n\nfunc Load() {}\n",
            ),
            (
                "main.go",
                "package main\n\nimport . \"example.com/m/b\"\n\nfunc main() {\n\tx := Box{}\n\tx.Run()\n\tLoad()\n\ty := Other{}\n\ty.Run()\n}\n",
            ),
        ],
    );
    for edge in [
        "proj.main.main -CALLS-> proj.box.Box.Run [exact]",
        "proj.main.main -CALLS-> proj.box.Load [exact]",
        "proj.main.main -CALLS-> proj.b.b.Other.Run [exact]",
    ] {
        assert!(has(&found, edge), "{edge}: {:?}", edges(&found));
    }
}

#[test]
fn a_dot_import_brings_no_name_the_files_own_package_declares() {
    let own = "package main\n\ntype config struct{}\n\nfunc (config) run() {}\n\ntype Box struct{}\n\nfunc (Box) Open() {}\n";
    let found = calls(
        "dot_import_own_names",
        &[
            ("b/b.go", "package b\n\ntype config struct{}\n\nfunc (config) run() {}\n\nfunc Load() {}\n"),
            ("b/b_test.go", "package b\n\ntype Box struct{}\n\nfunc (Box) Open() {}\n"),
            ("own.go", own),
            (
                "main.go",
                "package main\n\nimport . \"example.com/m/b\"\n\nfunc taken(c config, b Box) {\n\tc.run()\n\tb.Open()\n\tLoad()\n}\n\nfunc made() {\n\tc := config{}\n\tc.run()\n}\n",
            ),
        ],
    );
    for edge in [
        "proj.main.taken -CALLS-> proj.own.config.run [exact]",
        "proj.main.taken -CALLS-> proj.own.Box.Open [exact]",
        "proj.main.taken -CALLS-> proj.b.b.Load [exact]",
        "proj.main.made -CALLS-> proj.own.config.run [exact]",
    ] {
        assert!(has(&found, edge), "{edge}: {:?}", edges(&found));
    }
}

#[test]
fn a_fields_type_is_read_where_the_field_is_declared() {
    let package = |name: &str, result: &str| {
        format!(
            "package {name}\n\ntype Item struct{{}}\n\nfunc (Item) Get() {result} {{ return {result}{{}} }}\n\ntype {result} struct{{}}\n\nfunc ({result}) Run() {{}}\n\ntype Holder struct {{\n\tValue Item\n}}\n"
        )
    };
    let found = calls(
        "field_type_scope",
        &[
            ("a/a.go", &package("a", "First")),
            ("b/b.go", &package("b", "Second")),
            (
                "main.go",
                "package main\n\nimport (\n\t\"example.com/m/a\"\n\t. \"example.com/m/b\"\n)\n\nfunc use(h a.Holder, other Item) {\n\tr := h.Value.Get()\n\tr.Run()\n}\n",
            ),
        ],
    );
    let edge = "proj.main.use -CALLS-> proj.a.a.First.Run [exact]";
    assert!(has(&found, edge), "{:?}", edges(&found));
}

#[test]
fn a_fields_type_is_found_in_any_file_of_its_package() {
    let item = |result: &str| {
        format!(
            "\n\ntype Item struct{{}}\n\nfunc (Item) Get() {result} {{ return {result}{{}} }}\n\ntype {result} struct{{}}\n\nfunc ({result}) Run() {{}}\n"
        )
    };
    let holder = "package b\n\ntype Holder struct {\n\tValue Item\n}\n";
    let caller = "\nfunc use(h Holder) {\n\tr := h.Value.Get()\n\tr.Run()\n}\n";
    let other = format!("package a{}", item("First"));
    let beside_the_caller = format!("package b{}{caller}", item("Second"));
    let on_its_own = format!("package b{}", item("Second"));
    let alone = format!("package b\n{caller}");
    for (case, files, declaring) in [
        (
            "field_type_beside_the_caller",
            vec![("b/caller.go", beside_the_caller.as_str())],
            "caller",
        ),
        (
            "field_type_in_a_third_file",
            vec![("b/caller.go", alone.as_str()), ("b/item.go", &on_its_own)],
            "item",
        ),
    ] {
        let mut files = files;
        files.extend([("a/a.go", other.as_str()), ("b/holder.go", holder)]);
        let found = calls(case, &files);
        for edge in [
            format!("proj.b.caller.use -CALLS-> proj.b.{declaring}.Item.Get [exact]"),
            format!("proj.b.caller.use -CALLS-> proj.b.{declaring}.Second.Run [exact]"),
        ] {
            assert!(has(&found, &edge), "{edge}: {:?}", edges(&found));
        }
    }
}

#[test]
fn a_dot_import_brings_nothing_of_a_test_file() {
    let declares = |package: &str| {
        format!(
            "package {package}\n\ntype Box struct{{}}\n\nfunc (Box) Run() {{}}\n\nfunc Load() {{}}\n"
        )
    };
    let found = calls(
        "dot_import_test_file",
        &[
            ("b/b.go", "package b\n\nfunc Other() {}\n"),
            ("b/b_test.go", &declares("b")),
            ("c/c.go", &declares("c")),
            (
                "main.go",
                "package main\n\nimport (\n\t. \"example.com/m/b\"\n\t. \"example.com/m/c\"\n)\n\nfunc use(x Box) {\n\tx.Run()\n\tLoad()\n\tOther()\n}\n",
            ),
        ],
    );
    for edge in [
        "proj.main.use -CALLS-> proj.c.c.Box.Run [exact]",
        "proj.main.use -CALLS-> proj.c.c.Load [exact]",
        "proj.main.use -CALLS-> proj.b.b.Other [exact]",
    ] {
        assert!(has(&found, edge), "{edge}: {:?}", edges(&found));
    }
}

#[test]
fn an_external_test_reaches_what_its_packages_test_files_export() {
    // `export_test.go` opens a package to its external tests.
    let exports = "package store\n\ntype Box struct{}\n\nfunc (Box) Run() {}\n\nfunc Load() {}\n";
    let found = calls(
        "dot_import_export_test",
        &[
            ("a/a.go", &exports.replace("store", "a")),
            ("store/store.go", "package store\n"),
            ("store/export_test.go", exports),
            (
                "store/store_test.go",
                "package store_test\n\nimport . \"example.com/m/store\"\n\nfunc check(x Box) {\n\tx.Run()\n\tLoad()\n}\n",
            ),
        ],
    );
    for edge in [
        "proj.store.store_test.check -CALLS-> proj.store.export_test.Box.Run [exact]",
        "proj.store.store_test.check -CALLS-> proj.store.export_test.Load [exact]",
    ] {
        assert!(has(&found, edge), "{edge}: {:?}", edges(&found));
    }
}

#[test]
fn an_imported_package_function_is_exact() {
    let found = calls(
        "imported",
        &[
            ("util/u.go", "package util\n\nfunc Helper() {}\n"),
            (
                "main.go",
                "package main\n\nimport \"example.com/m/util\"\n\nfunc main() {\n\tutil.Helper()\n\tfmt.Println()\n}\n",
            ),
        ],
    );
    assert!(
        has(&found, "proj.main.main -CALLS-> proj.util.u.Helper [exact]"),
        "{:?}",
        edges(&found)
    );
    let main = found
        .files
        .iter()
        .find(|file| file.path == "main.go")
        .unwrap();
    assert!(main.unresolved.contains("Println"));
}

#[test]
fn the_type_checker_names_the_callee_and_the_external_site() {
    let files = [(
        "t.go",
        "package t\n\nfunc a() {}\nfunc b() {}\n\nfunc run() {\n\ta()\n\tb()\n}\n",
    )];
    let mut facts = SiteFacts::default();
    // `a()` at line 7, column 1 is proven to call `b`; `b()` leaves the module.
    facts.calls.insert(
        ("t.go".to_owned(), 7, 1, "a".to_owned()),
        ("t.go".to_owned(), 4, 5),
    );
    facts
        .externals
        .insert(("t.go".to_owned(), 8, 1, "b".to_owned()));
    let found = calls_on(2, "facts", &files, &facts);
    assert!(
        has(&found, "proj.t.run -CALLS-> proj.t.b [exact]"),
        "{:?}",
        edges(&found)
    );
    assert!(!has(&found, "proj.t.run -CALLS-> proj.t.a [exact]"));
    let file = &found.files[0];
    assert!(file.unresolved.contains("b"));
}

#[test]
fn a_package_variable_the_type_checker_names_reaches_its_function() {
    let files = [(
        "t.go",
        "package t\n\nfunc help() {}\nvar show = help\n\n\
         func run() {\n\tshow()\n}\nfunc local(show func()) {\n\tshow()\n}\n",
    )];
    // The compiler says only that both calls go through a variable.
    let mut facts = SiteFacts::default();
    for line in [7, 10] {
        facts
            .externals
            .insert(("t.go".to_owned(), line, 1, "show".to_owned()));
    }
    let found = calls_on(2, "held_function", &files, &facts);
    assert!(
        has(&found, "proj.t.run -CALLS-> proj.t.help [exact]"),
        "{:?}",
        edges(&found)
    );
    assert!(!has(&found, "proj.t.local -CALLS-> proj.t.help [exact]"));
}

#[test]
fn the_type_checker_names_an_interface_method_by_its_name_token() {
    // A range over a package variable leaves the walk no type: only the
    // fact, which names the interface method's name token, binds the call.
    let files = [
        (
            "p/s.go",
            "package p\n\ntype Shape interface {\n\tArea() float64\n}\n\n\
             type Square struct{}\n\nfunc (q Square) Area() float64 { return 1 }\n\n\
             var All = []Shape{}\n",
        ),
        (
            "p/use.go",
            "package p\n\nfunc Total() {\n\tfor _, s := range All {\n\t\ts.Area()\n\t}\n}\n",
        ),
    ];
    let guessed = calls_on(2, "interface_fact_off", &files, &SiteFacts::default());
    assert!(
        !has(
            &guessed,
            "proj.p.use.Total -CALLS-> proj.p.s.Shape.Area [exact]"
        ),
        "{:?}",
        edges(&guessed)
    );
    let mut facts = SiteFacts::default();
    facts.calls.insert(
        ("p/use.go".to_owned(), 5, 4, "Area".to_owned()),
        ("p/s.go".to_owned(), 4, 1),
    );
    let found = calls_on(2, "interface_fact_on", &files, &facts);
    assert!(
        has(
            &found,
            "proj.p.use.Total -CALLS-> proj.p.s.Shape.Area [exact]"
        ),
        "{:?}",
        edges(&found)
    );
    assert!(edges(&found)
        .iter()
        .any(|edge| edge.starts_with("proj.p.use.Total -CALLS-> proj.p.s.Square.Area ")));
}

#[test]
fn an_interface_call_dispatches_to_its_implementers() {
    let found = calls(
        "dispatch",
        &[(
            "s.go",
            "package s\n\ntype Shape interface {\n\tArea() float64\n}\n\n\
             type Square struct{}\n\nfunc (q Square) Area() float64 { return 1 }\n\n\
             func Total(x Shape) float64 {\n\treturn x.Area()\n}\n",
        )],
    );
    assert!(
        has(&found, "proj.s.Total -CALLS-> proj.s.Shape.Area [exact]"),
        "{:?}",
        edges(&found)
    );
    assert!(has(
        &found,
        "proj.s.Total -CALLS-> proj.s.Square.Area [heuristic]"
    ));
}

#[test]
fn a_call_through_embedded_interfaces_binds_the_method_they_embed() {
    // The link's embeds are the interfaces' parents: `I0` holds `M` through
    // `I1` and `I2`, so the call names `I2.M` and dispatches to `T.M`.
    let found = calls(
        "embed_chain",
        &[
            (
                "p/chain.go",
                "package p\n\ntype I0 interface {\n\tI1\n}\n\ntype I1 interface {\n\tI2\n}\n\n\
                 type I2 interface {\n\tM()\n}\n",
            ),
            (
                "p/t.go",
                "package p\n\ntype T struct{}\n\nfunc (T) M() {}\n\nvar _ I0 = T{}\n",
            ),
            ("p/call.go", "package p\n\nfunc Call(i I0) {\n\ti.M()\n}\n"),
        ],
    );
    assert!(
        has(
            &found,
            "proj.p.call.Call -CALLS-> proj.p.chain.I2.M [exact]"
        ),
        "{:?}",
        edges(&found)
    );
    assert!(has(
        &found,
        "proj.p.call.Call -CALLS-> proj.p.t.T.M [heuristic]"
    ));
}

#[test]
fn a_typed_chain_resolves_up_to_pythons_cap_and_no_further() {
    let source = |hops: usize| {
        format!(
            "package p\ntype Command struct{{}}\nfunc (c *Command) Root() *Command {{ return c }}\n\
             func (c *Command) Run() int {{ return 1 }}\nfunc (c *Command) Use() int {{ return c{}.Run() }}\n",
            ".Root()".repeat(hops)
        )
    };
    let under = calls("chain_under_cap", &[("m.go", &source(40))]);
    assert!(
        has(
            &under,
            "proj.m.Command.Use -CALLS-> proj.m.Command.Run [exact]"
        ),
        "{:?}",
        edges(&under)
    );
    let roots = edges(&under)
        .iter()
        .filter(|edge| edge.as_str() == "proj.m.Command.Use -CALLS-> proj.m.Command.Root [exact]")
        .count();
    assert_eq!(roots, 40);
    let past = calls(
        "chain_past_cap",
        &[("m.go", &source(super::walk::MAX_RECEIVER_CHAIN_HOPS + 5))],
    );
    assert!(has(
        &past,
        "proj.m.Command.Use -CALLS-> proj.m.Command.Root [exact]"
    ));
    assert!(!edges(&past)
        .iter()
        .any(|edge| edge.ends_with("proj.m.Command.Run [exact]")));
}

#[test]
fn build_variants_of_a_function_are_each_called() {
    let found = calls(
        "variants",
        &[
            ("p/a_linux.go", "package p\n\nfunc impl() {}\n"),
            ("p/a_windows.go", "package p\n\nfunc impl() {}\n"),
            ("p/run.go", "package p\n\nfunc Run() {\n\timpl()\n}\n"),
        ],
    );
    let found_edges = edges(&found);
    assert!(
        found_edges
            .iter()
            .any(|edge| edge.starts_with("proj.p.run.Run -CALLS-> proj.p.a_linux.impl")),
        "{found_edges:?}"
    );
    assert!(found_edges
        .iter()
        .any(|edge| edge.starts_with("proj.p.run.Run -CALLS-> proj.p.a_windows.impl")));
}

#[test]
fn a_callback_lands_where_the_callable_parameter_is_invoked() {
    let found = calls(
        "callable_flow",
        &[(
            "f.go",
            "package f\n\nfunc greet() {}\n\nfunc run(fn func()) {\n\tfn()\n}\n\nfunc Main() {\n\trun(greet)\n}\n",
        )],
    );
    let flow: Vec<&Row> = found.flow_rows.iter().collect();
    assert!(
        flow.iter().any(|row| row.start.1 == "proj.f.run"
            && row.end.1 == "proj.f.greet"
            && text(row, "via_param").as_deref() == Some("fn")),
        "{:?}",
        edges(&found)
    );
}

// A callable passed by name resolves under the caller's Go rules, as a call
// by that name does. Python's call pass resolved such names with no language,
// so none of the three rules below held for them, which golang/tools showed;
// resolved with the caller's language, its rows are these.

#[test]
fn a_local_passed_by_name_is_the_local_not_the_package_function() {
    let found = calls(
        "passed_local",
        &[(
            "p.go",
            "package p\n\nfunc authors(authors []string) int {\n\treturn len(authors)\n}\n",
        )],
    );
    // The parameter masks even a name-only guess at the function (#3141).
    for rel_type in [CALLS, REFERENCES] {
        assert!(
            resolutions(&found, "proj.p.authors", rel_type, "proj.p.authors").is_empty(),
            "{:?}",
            edges(&found)
        );
    }
}

#[test]
fn a_function_of_a_sibling_file_passed_by_name_is_exact() {
    let found = calls(
        "passed_sibling",
        &[
            ("a.go", "package p\n\nfunc handler() {}\n"),
            (
                "b.go",
                "package p\n\nimport \"sort\"\n\nfunc Use(xs []int) {\n\tsort.Slice(xs, handler)\n}\n",
            ),
        ],
    );
    assert!(
        has(&found, "proj.b.Use -REFERENCES-> proj.a.handler [exact]")
            && resolutions(&found, "proj.b.Use", CALLS, "proj.a.handler").is_empty(),
        "{:?}",
        edges(&found)
    );
}

#[test]
fn a_table_entry_shadowed_by_a_parameter_is_a_guess() {
    let found = calls(
        "table_shadowed",
        &[
            (
                "a.go",
                "package p\n\nfunc handler(i, j int) bool { return i < j }\n",
            ),
            (
                "b.go",
                "package p\n\n\
                 func TableParam(handler func(int, int) bool) {\n\
                 \txs := []func(int, int) bool{handler}\n\t_ = xs\n}\n\n\
                 func TablePkg() {\n\txs := []func(int, int) bool{handler}\n\t_ = xs\n}\n",
            ),
        ],
    );
    // A function value stored in a composite literal is resolved in its
    // caller. Only the unshadowed name can reach the sibling file.
    assert!(resolutions(&found, "proj.b.TableParam", CALLS, "proj.a.handler").is_empty());
    assert_eq!(
        resolutions(&found, "proj.b.TableParam", REFERENCES, "proj.a.handler"),
        BTreeSet::new(),
        "{:?}",
        edges(&found)
    );
    assert!(resolutions(&found, "proj.b.TablePkg", CALLS, "proj.a.handler").is_empty());
    assert_eq!(
        resolutions(&found, "proj.b.TablePkg", REFERENCES, "proj.a.handler"),
        exact(),
        "{:?}",
        edges(&found)
    );
}

#[test]
fn a_bare_name_passed_in_a_method_names_no_method() {
    let found = calls(
        "passed_bare",
        &[(
            "p.go",
            "package p\n\nimport \"fmt\"\n\ntype T struct{}\n\n\
             func (t T) format() string { return \"\" }\n\n\
             func (t T) Printf(format string) {\n\tfmt.Println(format)\n}\n",
        )],
    );
    // `format` is the parameter: a bare name never reaches the method (#3783).
    assert!(
        !edges(&found).iter().any(|edge| edge
            .starts_with("proj.p.T.Printf -CALLS-> proj.p.T.format")
            || edge.starts_with("proj.p.T.Printf -REFERENCES-> proj.p.T.format")),
        "{:?}",
        edges(&found)
    );
}

// A local hides the package function only where it is in scope, so a name
// passed by name is resolved at its own position, as a call is: before an
// inner block that declares the same name, or after that block closes, it is
// the package's function again (PR #3829 review). Python's
// `test_go_passed_function_language.py` holds its pass to the same snippet.
const SHADOW: &str = "package shadow\n\nimport \"sort\"\n\n\
     func helper(i, j int) bool { return i < j }\n\n\
     func run(f func(int, int) bool) bool { return f(1, 2) }\n\n\
     func factory() func(int, int) bool { return helper }\n\n\
     func Before(xs []int) {\n\tsort.Slice(xs, helper)\n\tkept := helper\n\t_ = kept\n\
     \tif true {\n\t\thelper := 1\n\t\t_ = helper + 1\n\t}\n}\n\n\
     func After(xs []int) func(int, int) bool {\n\tif true {\n\t\thelper := 1\n\
     \t\t_ = helper + 1\n\t}\n\tsort.Slice(xs, helper)\n\tkept := helper\n\t_ = kept\n\
     \trun(helper)\n\treturn helper\n}\n\n\
     func Inside(xs []int) {\n\tif true {\n\
     \t\thelper := func(i, j int) bool { return i > j }\n\
     \t\tsort.Slice(xs, helper)\n\t}\n}\n\n\
     func Alias() {\n\tif true {\n\t\tfactory := 1\n\t\t_ = factory + 1\n\t}\n\
     \tf := factory()\n\tf(1, 2)\n}\n";

/// The resolutions of every row from `start` to `end` of `rel_type`.
fn resolutions(found: &Calls, start: &str, rel_type: &str, end: &str) -> BTreeSet<String> {
    rows(found)
        .into_iter()
        .filter(|row| row.start.1 == start && row.rel_type == rel_type && row.end.1 == end)
        .map(|row| text(row, "resolution").unwrap_or_default())
        .collect()
}

fn exact() -> BTreeSet<String> {
    BTreeSet::from(["exact".to_owned()])
}

#[test]
fn a_name_passed_before_or_after_the_block_of_its_local_is_the_function() {
    let found = calls("passed_outside_block", &[("shadow.go", SHADOW)]);
    // `sort.Slice(xs, helper)` and `kept := helper` before an inner block's
    // `helper := 1`, or after it closes: no local is in scope there.
    for caller in ["proj.shadow.Before", "proj.shadow.After"] {
        assert!(resolutions(&found, caller, CALLS, "proj.shadow.helper").is_empty());
        assert_eq!(
            resolutions(&found, caller, REFERENCES, "proj.shadow.helper"),
            exact(),
            "{caller}: {:?}",
            edges(&found)
        );
    }
}

#[test]
fn a_name_passed_to_a_first_party_callee_after_the_block_is_exact() {
    let found = calls("passed_after_block", &[("shadow.go", SHADOW)]);
    // `run(helper)`: the edge from `run`, which invokes its parameter, keeps
    // the verdict the passed name resolved with.
    assert_eq!(
        resolutions(&found, "proj.shadow.run", "CALLS", "proj.shadow.helper"),
        exact(),
        "{:?}",
        edges(&found)
    );
}

#[test]
fn a_row_is_kept_without_spare_room() {
    // Every row of the repository is held until the run has written it.
    let found = calls(
        "spare_room",
        &[(
            "m.go",
            "package m\n\
             func Help() {}\n\
             func Take(f func()) { f() }\n\
             func Run() {\n\
             \tHelp()\n\
             \tTake(Help)\n\
             \tHelp()\n\
             \tHelp()\n\
             }\n",
        )],
    );
    assert!(!found.flow_rows.is_empty());
    for row in rows(&found) {
        assert_eq!(row.properties.capacity(), row.properties.len(), "{row:?}");
    }
    for file in &found.files {
        // A list grown a row at a time has room for eight.
        assert_eq!(file.rows.len(), 5);
        assert_eq!(file.rows.capacity(), file.rows.len());
    }
}

#[test]
fn a_name_passed_inside_the_block_of_its_local_is_a_guess() {
    let found = calls("passed_inside_block", &[("shadow.go", SHADOW)]);
    // Inside the block the name is the local closure.
    assert!(resolutions(&found, "proj.shadow.Inside", CALLS, "proj.shadow.helper").is_empty());
    assert_eq!(
        resolutions(
            &found,
            "proj.shadow.Inside",
            REFERENCES,
            "proj.shadow.helper"
        ),
        BTreeSet::new(),
        "{:?}",
        edges(&found)
    );
}

#[test]
fn a_factory_bound_after_the_block_of_its_local_keeps_its_call() {
    let found = calls("factory_after_block", &[("shadow.go", SHADOW)]);
    // `f := factory()` after the block binds the package's `factory`
    // exactly, so `f(1, 2)`, which hands it no callback, is still recorded
    // for the finalize; taken for a guess, it was dropped.
    assert_eq!(
        resolutions(&found, "proj.shadow.Alias", "CALLS", "proj.shadow.factory"),
        exact(),
        "{:?}",
        edges(&found)
    );
    let recorded: Vec<(&str, &str)> = found
        .files
        .iter()
        .flat_map(|file| &file.flow.factory_calls)
        .map(|call| (call.scope.1.as_str(), call.factory_qn.as_str()))
        .collect();
    assert!(
        recorded.contains(&("proj.shadow.Alias", "proj.shadow.factory")),
        "{recorded:?}"
    );
}

/// Factories handing back a function: by name, through its package, as one
/// of two values, and by a parameter's name (#3834).
const RETURNED: &str = "package main\n\nimport \"example.com/m/util\"\n\n\
     func helper() {}\n\nfunc other() {}\n\n\
     func named() func() { return helper }\n\n\
     func selected() func() { return util.Helper }\n\n\
     func pair() (func(), error) { return helper, nil }\n\n\
     func shadowed(helper func()) func() { return helper }\n\n\
     func Named() {\n\tf := named()\n\tf()\n}\n\n\
     func Selected() {\n\tn, f := 1, selected()\n\t_ = n\n\tf()\n}\n\n\
     func Pair() {\n\tf, _ := pair()\n\tf()\n}\n\n\
     func Shadowed() {\n\tf := shadowed(other)\n\tf()\n}\n";

#[test]
fn a_function_a_factory_returns_is_called_through_its_local() {
    let found = calls(
        "returned_callables",
        &[
            ("util/u.go", "package util\n\nfunc Helper() {}\n"),
            ("main.go", RETURNED),
        ],
    );
    // A single returned value, a name or a package's member, is read out of
    // the return's expression list, and `n, f := 1, selected()` binds `f`,
    // the name in the call's own position.
    assert!(
        has(&found, "proj.main.Named -CALLS-> proj.main.helper [exact]"),
        "{:?}",
        edges(&found)
    );
    assert!(
        has(
            &found,
            "proj.main.Selected -CALLS-> proj.util.u.Helper [exact]"
        ),
        "{:?}",
        edges(&found)
    );
    // `return helper, nil` hands back no one callable, and a parameter
    // named `helper` makes the package function only the name trie's guess.
    for caller in ["proj.main.Pair", "proj.main.Shadowed"] {
        assert!(
            resolutions(&found, caller, "CALLS", "proj.main.helper").is_empty(),
            "{caller}: {:?}",
            edges(&found)
        );
    }
}

#[test]
fn the_same_rows_on_one_thread_two_and_four() {
    let files = [
        (
            "util/u.go",
            "package util\n\nfunc Helper() int { return 1 }\n",
        ),
        (
            "main.go",
            "package main\n\nimport \"example.com/m/util\"\n\ntype T struct{ n int }\n\n\
             func (t *T) M() int { return util.Helper() }\n\n\
             func main() {\n\tt := &T{}\n\tt.M()\n\tfor _, x := range []T{} {\n\t\tx.M()\n\t}\n}\n",
        ),
    ];
    let one = calls_on(1, "threads_one", &files, &SiteFacts::default());
    for threads in [2, 4] {
        let other = calls_on(
            threads,
            &format!("threads_{threads}"),
            &files,
            &SiteFacts::default(),
        );
        assert_eq!(one, other, "{threads} threads");
    }
}

// A C# `namespace Util` in `Core.cs` holds `proj.Core.Util.<name>` under
// Go's module of `Core/Util.go` (#3944 review): Go's `Helper` is
// `Helper@3`. A bare `Helper()` finds the C# class by the module's name, but
// means Go's own definitions: it takes the label of Go's first and calls it,
// constructing no C# class (#3954).

#[test]
fn a_bare_call_beside_another_language_s_class_calls_go_s_own_variant() {
    let files = [
        (
            "Core/Util.go",
            "package util\n\nfunc Helper() {}\n\nfunc Use() {\n\tHelper()\n}\n",
        ),
        (
            "Core/x.go",
            "package util\n\nfunc Other() {\n\tHelper()\n}\n",
        ),
    ];
    let held = [("proj.Core.Util.Helper", "Class")];

    let found = calls_holding(1, "held_bare", &files, &SiteFacts::default(), &held);
    let alone = calls("held_bare_alone", &files);

    let helper_edges: BTreeSet<String> = edges(&found)
        .into_iter()
        .filter(|edge| edge.contains("> proj.Core.Util.Helper"))
        .collect();
    assert_eq!(
        helper_edges,
        BTreeSet::from([
            "proj.Core.Util.Use -CALLS-> proj.Core.Util.Helper@3 [exact]".to_owned(),
            "proj.Core.x.Other -CALLS-> proj.Core.Util.Helper@3 [exact]".to_owned(),
        ])
    );
    assert!(edges(&alone)
        .contains(&"proj.Core.Util.Use -CALLS-> proj.Core.Util.Helper [exact]".to_owned()));
}

// A file read when the run hashed it and out of reach by stage 7 has no
// calls, and is named so the run marks it to be read again (#3950 review).

#[test]
fn a_file_it_cannot_read_again_is_named_unreadable() {
    let files = [
        ("p/a.go", "package p\n\nfunc helper() {}\n"),
        ("p/b.go", "package p\n\nfunc Use() {\n\thelper()\n}\n"),
        ("p/c.go", "package p\n\nfunc Other() {\n\thelper()\n}\n"),
    ];
    let found = calls_after(
        2,
        "unreadable",
        &files,
        &SiteFacts::default(),
        &[],
        |root, _| {
            let blocked = root.join("p/b.go");
            fs::remove_file(&blocked).unwrap();
            fs::create_dir(&blocked).unwrap();
        },
    );

    assert_eq!(found.unreadable, vec!["p/b.go".to_owned()]);
    let walked: Vec<&str> = found.files.iter().map(|file| file.path.as_str()).collect();
    assert_eq!(walked, ["p/a.go", "p/c.go"]);
    assert!(has(
        &found,
        "proj.p.c.Other -CALLS-> proj.p.a.helper [exact]"
    ));
    assert!(!edges(&found)
        .iter()
        .any(|edge| edge.starts_with("proj.p.b.")));
    assert!(calls("readable", &files).unreadable.is_empty());
}

// A file edited after the index read it is read apart from it at stage 7:
// none of its rows is kept, nor what it passes the callable flow, whose
// edges start in other files (#3975 review).

#[test]
fn a_file_read_apart_from_its_index_passes_nothing_to_the_callable_flow() {
    let files = [
        (
            "p/p.go",
            "package p\n\nfunc Apply(f func()) {\n\tf()\n}\n\nfunc A() {}\n\nfunc B() {}\n",
        ),
        (
            "q/q.go",
            "package q\n\nimport \"example.com/m/p\"\n\nfunc Use() {\n\tp.Apply(p.A)\n}\n",
        ),
    ];
    let stable = calls("read_as_indexed", &files);
    assert!(has(&stable, "proj.p.p.Apply -CALLS-> proj.p.p.A [exact]"));
    assert!(stable.apart.is_empty());

    let found = calls_after(
        2,
        "read_apart",
        &files,
        &SiteFacts::default(),
        &[],
        |root, _| {
            let edited = files[1].1.replace("p.A)", "p.B)");
            fs::write(root.join("q/q.go"), edited).unwrap();
        },
    );

    assert_eq!(found.apart, vec!["q/q.go".to_owned()]);
    let walked: Vec<&str> = found.files.iter().map(|file| file.path.as_str()).collect();
    assert_eq!(walked, ["p/p.go"]);
    let found_edges = edges(&found);
    assert!(
        !found_edges
            .iter()
            .any(|edge| edge.starts_with("proj.p.p.Apply")),
        "{found_edges:?}"
    );
}

// A run that walks the file passing a callback but not the receiver's, as
// a sync that re-parses the caller alone does, writes no edge from the
// receiver: where it invokes the parameter only its own walk tells, and the
// receiver keeps the edges that walk wrote (#3975).

#[test]
fn a_callback_into_a_receiver_the_run_did_not_walk_writes_no_edge() {
    let files = [
        (
            "p/p.go",
            "package p\n\nfunc Apply(f func()) {\n\tf()\n}\n\nfunc A() {}\n",
        ),
        (
            "q/q.go",
            "package q\n\nimport \"example.com/m/p\"\n\nfunc Use() {\n\tp.Apply(p.A)\n}\n",
        ),
    ];
    let found = calls_after(
        2,
        "receiver_not_walked",
        &files,
        &SiteFacts::default(),
        &[],
        |_, paths| paths.retain(|path| path != "p/p.go"),
    );

    let walked: Vec<&str> = found.files.iter().map(|file| file.path.as_str()).collect();
    assert_eq!(walked, ["q/q.go"]);
    let found_edges = edges(&found);
    assert!(
        !found_edges
            .iter()
            .any(|edge| edge.starts_with("proj.p.p.Apply")),
        "{found_edges:?}"
    );
    assert!(has(&found, "proj.q.q.Use -CALLS-> proj.p.p.Apply [exact]"));
}

// A sibling file's result types each package's local, from the one table
// of free functions a run builds (#3950 review).

#[test]
fn a_sibling_file_s_result_types_each_package_s_locals() {
    let files = [
        (
            "a/new.go",
            "package a\n\ntype T struct{}\n\nfunc (t *T) Run() {}\n\nfunc New() *T { return nil }\n",
        ),
        ("a/use.go", "package a\n\nfunc Use() {\n\tx := New()\n\tx.Run()\n}\n"),
        (
            "b/new.go",
            "package b\n\ntype U struct{}\n\nfunc (u *U) Run() {}\n\nfunc New() *U { return nil }\n",
        ),
        ("b/use.go", "package b\n\nfunc Use() {\n\tx := New()\n\tx.Run()\n}\n"),
        ("b/more.go", "package b\n\nfunc More() {\n\ty := New()\n\ty.Run()\n}\n"),
    ];
    let found = calls("sibling_results", &files);

    for edge in [
        "proj.a.use.Use -CALLS-> proj.a.new.T.Run [exact]",
        "proj.b.use.Use -CALLS-> proj.b.new.U.Run [exact]",
        "proj.b.more.More -CALLS-> proj.b.new.U.Run [exact]",
    ] {
        assert!(has(&found, edge), "{edge}: {:?}", edges(&found));
    }
}

// A factory in a chain is its package's function of that name: not a
// method of it, nor a subpackage's (#3950 review).

#[test]
fn a_factory_in_a_chain_is_its_package_s_function_by_name() {
    let files = [
        (
            "q/f.go",
            "package q\n\ntype T struct{}\n\nfunc (t *T) Run() {}\n\n\
             func Factory() *T { return &T{} }\n\n\
             type W struct{}\n\nfunc (w *W) Run() {}\n\nfunc (w *W) Factory() *W { return w }\n",
        ),
        (
            "q/use.go",
            "package q\n\nfunc Use() {\n\tFactory().Run()\n}\n",
        ),
        (
            "q/sub/f.go",
            "package sub\n\ntype V struct{}\n\nfunc (v *V) Run() {}\n\n\
             func Factory() *V { return &V{} }\n",
        ),
    ];
    let found = calls("factory_suffix", &files);

    assert!(
        has(&found, "proj.q.use.Use -CALLS-> proj.q.f.T.Run [exact]"),
        "{:?}",
        edges(&found)
    );
    assert!(!edges(&found)
        .iter()
        .any(|edge| edge.starts_with("proj.q.use.Use")
            && (edge.contains("V.Run") || edge.contains("W.Run"))));
}

// Each block's `x := x.Next()` reads the enclosing block's `x`, whose type
// is inferred once per caller (#3950 review).

/// `depth` blocks nested in one function, each redeclaring `x` from the
/// enclosing block's `x` and marking it: `x` is `T<depth>` in block `depth`.
fn nested_redeclarations(depth: usize) -> String {
    let mut text = String::from("package n\n\n");
    for level in 0..=depth {
        text.push_str(&format!(
            "type T{level} struct{{}}\n\nfunc (T{level}) Next() T{} {{ return T{}{{}} }}\n\n\
             func (T{level}) Mark() {{}}\n\n",
            level + 1,
            level + 1
        ));
    }
    text.push_str("func Walk() {\n\tx := T0{}\n\tx.Mark()\n");
    for level in 1..=depth {
        let indent = "\t".repeat(level);
        text.push_str(&format!(
            "{indent}{{\n{indent}\tx := x.Next()\n{indent}\tx.Mark()\n"
        ));
    }
    for level in (1..=depth).rev() {
        text.push_str(&format!("{}}}\n", "\t".repeat(level)));
    }
    text.push_str("}\n");
    text
}

#[test]
fn each_nested_redeclaration_reads_the_enclosing_one() {
    let depth = 40;
    let text = nested_redeclarations(depth);
    let found = calls("nested", &[("n/n.go", text.as_str())]);

    for level in 0..=depth {
        let edge = format!("proj.n.n.Walk -CALLS-> proj.n.n.T{level}.Mark [exact]");
        assert!(has(&found, &edge), "{edge}: {:?}", edges(&found));
    }
}

// Two builds' copies of one method on a shared type: the second is `T.M@3`,
// found at its declaration, where the pass looks a body's caller up, so each
// body's calls are its own copy's (#3951, Python's #3952).

#[test]
fn each_build_s_copy_of_a_receiver_method_calls_out_of_its_own_body() {
    let found = calls(
        "variant_receiver_bodies",
        &[
            (
                "p/t.go",
                "package p\n\ntype T struct{}\n\nfunc a() {}\n\nfunc b() {}\n",
            ),
            ("p/m_linux.go", "package p\n\nfunc (T) M() {\n\ta()\n}\n"),
            ("p/m_windows.go", "package p\n\nfunc (T) M() {\n\tb()\n}\n"),
        ],
    );

    let method_calls: BTreeSet<String> = edges(&found)
        .into_iter()
        .filter(|edge| edge.starts_with("proj.p.t.T.M"))
        .collect();
    assert_eq!(
        method_calls,
        BTreeSet::from([
            "proj.p.t.T.M -CALLS-> proj.p.t.a [exact]".to_owned(),
            "proj.p.t.T.M@3 -CALLS-> proj.p.t.b [exact]".to_owned(),
        ])
    );
}

// A Python method `Util.Helper` of `Core/__init__.py`, walked after
// `Core/Util.go`, is `proj.Core.Util.Helper@2` beside Go's `func Helper`: a
// namesake in another language, no variant of Go's function, so a bare
// `Helper()` calls Go's alone, exactly (#3954).

#[test]
fn a_bare_call_takes_go_s_function_not_another_language_s_variant_of_it() {
    let files = [
        (
            "Core/Util.go",
            "package util\n\nfunc Helper() {}\n\nfunc Use() {\n\tHelper()\n}\n",
        ),
        (
            "Core/x.go",
            "package util\n\nfunc Other() {\n\tHelper()\n}\n",
        ),
    ];
    let held = [("proj.Core.Util.Helper@2", "Method")];

    let found = calls_holding(1, "held_variant", &files, &SiteFacts::default(), &held);

    let helper_calls: BTreeSet<String> = edges(&found)
        .into_iter()
        .filter(|edge| edge.contains("-CALLS-> proj.Core.Util.Helper"))
        .collect();
    assert_eq!(
        helper_calls,
        BTreeSet::from([
            "proj.Core.Util.Use -CALLS-> proj.Core.Util.Helper [exact]".to_owned(),
            "proj.Core.x.Other -CALLS-> proj.Core.Util.Helper [exact]".to_owned(),
        ])
    );
}

// Python's `def M` of `Core/Util/T.py` holds `proj.Core.Util.T.M`, and each
// build's `M` on Go's `T` takes a variant of it: a call `t.M()` bound to the
// Python function takes Go's label and fans out over both of Go's builds, as
// it does with no holder, and never reaches the Python function (#3954).

#[test]
fn two_builds_methods_beside_another_language_s_holder_both_take_the_call() {
    let files = [
        (
            "Core/Util.go",
            "package util\n\ntype T struct{}\n\nfunc Use(t T) {\n\tt.M()\n}\n",
        ),
        (
            "Core/t_linux.go",
            "//go:build linux\n\npackage util\n\nfunc (T) M() {}\n",
        ),
        (
            "Core/t_windows.go",
            "//go:build windows\n\npackage util\n\nfunc (T) M() {}\n",
        ),
    ];
    let held = [("proj.Core.Util.T.M", "Function")];

    let found = calls_holding(1, "held_builds", &files, &SiteFacts::default(), &held);
    let alone = calls("held_builds_alone", &files);

    // Each end and verdict, the target without its marker: with no holder
    // one build keeps the plain name the Python function holds beside them.
    let method_calls = |found: &Calls| -> Vec<(String, String, String)> {
        let mut calls: Vec<(String, String, String)> = rows(found)
            .into_iter()
            .filter(|row| row.start.1 == "proj.Core.Util.Use" && row.rel_type == "CALLS")
            .map(|row| {
                (
                    row.end.0.to_owned(),
                    natural(&row.end.1).to_owned(),
                    text(row, "resolution").unwrap_or_default(),
                )
            })
            .collect();
        calls.sort();
        calls
    };
    let held_targets: BTreeSet<String> = rows(&found)
        .into_iter()
        .filter(|row| row.start.1 == "proj.Core.Util.Use")
        .map(|row| row.end.1.clone())
        .collect();
    assert_eq!(held_targets.len(), 2, "{held_targets:?}");
    assert!(!held_targets.contains("proj.Core.Util.T.M"));
    assert_eq!(method_calls(&found), method_calls(&alone));
}

// A C# class `T` of `namespace Util` holds `proj.Core.Util.T`, so Go's
// `type T` is `T@3`: a literal or a conversion builds Go's own class alone,
// exactly, not the C# class as an overload of it (#3954).

#[test]
fn a_go_class_beside_another_language_s_class_is_built_alone() {
    let files = [(
        "Core/Util.go",
        "package util\n\ntype T struct{}\n\nfunc Use() {\n\t_ = T{}\n\t_ = T(struct{}{})\n}\n",
    )];
    let held = [("proj.Core.Util.T", "Class")];

    let found = calls_holding(1, "held_class", &files, &SiteFacts::default(), &held);

    let built: BTreeSet<String> = edges(&found)
        .into_iter()
        .filter(|edge| edge.contains("-INSTANTIATES-> "))
        .collect();
    assert_eq!(
        built,
        BTreeSet::from([
            "proj.Core.Util.Use -INSTANTIATES-> proj.Core.Util.T@3 [exact]".to_owned()
        ])
    );
}

// A Python method `Util.Helper` of `Core.py`, walked first, holds
// `proj.Core.Util.Helper`, and Go's `func Helper(f func())` is `Helper@3`:
// the callback a Go call passes binds Go's parameter, which Go's function
// invokes, so the flow lands on Go's `Helper@3` (#3954).

#[test]
fn a_callback_passed_to_go_s_variant_of_a_held_name_lands_where_it_is_invoked() {
    let files = [(
        "Core/Util.go",
        "package util\n\nfunc Helper(f func()) {\n\tf()\n}\n\nfunc cb() {}\n\n\
         func Use() {\n\tHelper(cb)\n}\n",
    )];
    let held = [("proj.Core.Util.Helper", "Method")];

    let found = calls_holding(1, "held_flow", &files, &SiteFacts::default(), &held);

    let found_edges = edges(&found);
    assert!(
        found_edges
            .contains(&"proj.Core.Util.Helper@3 -CALLS-> proj.Core.Util.cb [exact]".to_owned()),
        "{found_edges:?}"
    );
    assert!(!found_edges
        .iter()
        .any(|edge| edge.starts_with("proj.Core.Util.Helper -")));
}

#[test]
fn a_files_type_declarations_are_walked_once() {
    // Every composite literal of a shadowed type asks for the declaration
    // scopes; each ask once walked the whole file, O(literals x file size).
    // The file's declarations are walked on the first ask and kept.
    let mut lines: Vec<String> = [
        "package demo",
        "",
        "type Local struct{ n int }",
        "",
        "func shadow() {",
        "\ttype Local struct{ m int }",
        "\t_ = Local{}",
        "}",
    ]
    .map(str::to_owned)
    .to_vec();
    lines.extend((0..50).map(|i| format!("func use{i}() Local {{ return Local{{n: {i}}} }}")));
    let text = lines.join("\n") + "\n";

    calls("declarations_walked_once", &[("demo.go", &text)]);

    let key = super::walk::source_key(text.as_bytes());
    let walks = super::walk::WALKED_SOURCES
        .lock()
        .unwrap()
        .iter()
        .filter(|walked| **walked == key)
        .count();
    assert_eq!(walks, 1);
}

#[test]
fn a_generic_result_keeps_the_selected_receiver_argument() {
    let found = calls(
        "generic_result",
        &[(
            "w.go",
            r#"package w
type Widget struct{}
func (Widget) Render() {}
type Other struct{}
func (Other) Render() {}
type Pair[K, V any] struct { v V }
func (p *Pair[K, V]) Get() V { return p.v }
func Direct(b *Pair[Other, Widget]) { b.Get().Render() }
func Local(b *Pair[Widget, Other]) { w := b.Get(); w.Render() }
"#,
        )],
    );
    assert!(
        has(
            &found,
            "proj.w.Direct -CALLS-> proj.w.Widget.Render [exact]"
        ),
        "{:?}",
        edges(&found)
    );
    assert!(
        has(&found, "proj.w.Local -CALLS-> proj.w.Other.Render [exact]"),
        "{:?}",
        edges(&found)
    );
}

#[test]
fn indexed_children_call_the_element_interface_not_the_parent() {
    let found = calls(
        "indexed_children",
        &[(
            "w.go",
            r#"package w
type Node interface { Render() }
type Group struct { children []Node }
func (g Group) Render() { g.children[0].Render() }
type Leaf struct{}
func (Leaf) Render() {}
func Draw(nodes []Node) { nodes[0].Render() }
"#,
        )],
    );
    assert!(
        has(
            &found,
            "proj.w.Group.Render -CALLS-> proj.w.Node.Render [exact]"
        ),
        "{:?}",
        edges(&found)
    );
    assert!(
        has(&found, "proj.w.Draw -CALLS-> proj.w.Node.Render [exact]"),
        "{:?}",
        edges(&found)
    );
    assert!(!edges(&found)
        .iter()
        .any(|edge| edge.contains("proj.w.Group.Render -CALLS-> proj.w.Group.Render")));
}

#[test]
fn type_arguments_and_elements_follow_the_visible_declaration() {
    let found = calls(
        "visible_types",
        &[(
            "w.go",
            r#"package w
type Widget struct{}
func (Widget) Render() {}
type Other struct{}
func (Other) Render() {}
type T struct{}
func (T) Render() {}
type Box[T any] struct{ item T }
func (b Box[T]) Get() T { return b.item }
type Case[T any] struct{ item T }
func (b Case[T]) Get() T { return b.item }
func Outer(b Box[Widget]) { b.Get().Render() }
func Inner(b Box[Widget]) {
	{
		b := Case[Other]{}
		b.Get().Render()
	}
}
func Var(b Box[Widget]) {
	{
		var b *Case[Other]
		w := b.Get()
		w.Render()
	}
}
func Unknown[T any](b Box[T]) { b.Get().Render() }
func (b Box[T]) Own(c Box[T]) { c.Get().Render() }
func Element(xs []Widget) {
	if true {
		xs := []Other{{}}
		xs[0].Render()
	}
}
func Untyped(xs []Widget) {
	for _, xs := range load() {
		xs[0].Render()
	}
}
func Generic[T any](xs []T) { xs[0].Render() }
"#,
        )],
    );
    let found: Vec<_> = edges(&found)
        .into_iter()
        .filter(|edge| edge.contains(".Render ") && edge.contains("[exact]"))
        .collect();
    assert_eq!(
        found,
        [
            "proj.w.Outer -CALLS-> proj.w.Widget.Render [exact]",
            "proj.w.Inner -CALLS-> proj.w.Other.Render [exact]",
            "proj.w.Var -CALLS-> proj.w.Other.Render [exact]",
            "proj.w.Element -CALLS-> proj.w.Other.Render [exact]",
        ]
    );
}

#[test]
fn a_short_heavy_call_batch_uses_the_pool_in_walk_order() {
    let engine = Engine::new(4).unwrap();
    let counts = [40, 30, 36, 26];
    let actual = engine.map_init_weighted(
        &counts,
        |count| *count,
        || (),
        |_, count| (*count, rayon::current_thread_index().is_some()),
    );
    assert_eq!(actual, [(40, true), (30, true), (36, true), (26, true)]);
    for tiny in [&[300][..], &[2, 5, 1], &[]] {
        let workers = engine.map_init_weighted(
            tiny,
            |count| *count,
            || (),
            |_, _| rayon::current_thread_index(),
        );
        assert!(workers.iter().all(Option::is_none));
    }
}

#[test]
fn weighted_go_calls_keep_the_same_rows_and_flow_order_on_four_threads() {
    let generated: Vec<_> = (0..4)
        .map(|file| {
            let mut source = "package sample\n".to_owned();
            for f in 0..40 {
                source.push_str(&format!(
                    "func F{file}_{f}() {{ F{}_{f}() }}\n",
                    (file + 1) % 4
                ));
            }
            (format!("unit{file}.go"), source)
        })
        .collect();
    let files: Vec<_> = generated
        .iter()
        .map(|(path, source)| (path.as_str(), source.as_str()))
        .collect();
    let run = |threads| calls_on(threads, "weighted", &files, &SiteFacts::default());
    let serial = run(1);
    assert_eq!(rows(&serial).len(), 160);
    assert_eq!(serial, run(4));
}

#[test]
fn only_a_single_unmodified_package_alias_resolves() {
    let found = calls("package-alias", &[
        ("util/u.go", "package util\nfunc Help() {}\nvar (Show = Help)\nvar Change = Help\nfunc Run() { Show(); Change() }\n"),
        ("util/w.gen.go", "package util\nfunc init() { Change = nil }\n"),
        ("main.go", "package main\nimport \"example.com/m/util\"\nfunc main() { util.Show() }\n"),
    ]);
    assert!(
        has(&found, "proj.util.u.Run -CALLS-> proj.util.u.Help [exact]"),
        "{:?}",
        edges(&found)
    );
    assert!(
        has(&found, "proj.main.main -CALLS-> proj.util.u.Help [exact]"),
        "{:?}",
        edges(&found)
    );
    assert_eq!(
        edges(&found)
            .iter()
            .filter(|edge| edge.contains("proj.util.u.Run -CALLS->"))
            .count(),
        1
    );
}

fn lists_read(name: &str) -> usize {
    super::view::LISTS_READ
        .lock()
        .unwrap()
        .iter()
        .filter(|read| *read == name)
        .count()
}

/// `count` files of a package each, whose one function calls `call` twice on
/// a receiver of no known type and once inside a block of its own.
fn callers_of(count: usize, call: &str) -> Vec<(String, String)> {
    (0..count)
        .map(|at| {
            (
                format!("caller{at}/c.go"),
                format!(
                    "package caller{at}\nimport \"example.com/m/listed\"\n\
                     func Run{at}() {{\n\tn := 1\n\tx := listed.Unknown[n]\n\
                     \t{call}\n\t{call}\n\tif n > 0 {{\n\t\t{call}\n\t}}\n}}\n"
                ),
            )
        })
        .collect()
}

fn walked(name: &str, files: &[(String, String)], more: &[(&str, &str)]) -> Calls {
    let mut all: Vec<(&str, &str)> = files
        .iter()
        .map(|(path, text)| (path.as_str(), text.as_str()))
        .collect();
    all.extend(more);
    calls_on(4, name, &all, &SiteFacts::default())
}

#[test]
fn the_definitions_a_name_finds_are_listed_once_a_run() {
    let found = walked(
        "name_listed_once",
        &callers_of(12, "x.ListedOnceByName()"),
        &[(
            "listed/l.go",
            "package listed\ntype A struct{}\nfunc (a A) ListedOnceByName() {}\n",
        )],
    );
    let calls = edges(&found)
        .iter()
        .filter(|edge| edge.ends_with("-CALLS-> proj.listed.l.A.ListedOnceByName [heuristic]"))
        .count();
    assert_eq!(calls, 36, "{:?}", edges(&found));
    assert_eq!(lists_read("ListedOnceByName"), 1);
}

#[test]
fn a_package_s_members_are_listed_once_a_run() {
    let files: Vec<(String, String)> = callers_of(12, "listedonce.Help(x)")
        .into_iter()
        .map(|(path, text)| (path, text.replace("m/listed\"", "m/listedonce\"")))
        .collect();
    let found = walked(
        "package_listed_once",
        &files,
        &[(
            "listedonce/l.go",
            "package listedonce\nfunc Help(n int) {}\nfunc Other() {}\n",
        )],
    );
    let calls = edges(&found)
        .iter()
        .filter(|edge| edge.ends_with("-CALLS-> proj.listedonce.l.Help [exact]"))
        .count();
    assert_eq!(calls, 36, "{:?}", edges(&found));
    assert_eq!(lists_read("proj.listedonce"), 1);
}

#[test]
fn each_caller_of_a_listed_name_still_reaches_its_nearest() {
    // The list is the run's, the choice each caller's: the first caller's
    // choice is not the answer for a caller of another package.
    let caller = |package: &str| {
        format!(
            "package {package}\nfunc Run() {{\n\tn := 1\n\tx := Unknown[n]\n\tx.NearestOf()\n}}\n"
        )
    };
    let method = "type T struct{}\nfunc (t T) NearestOf() {}\n";
    let (left, right) = (caller("left"), caller("right"));
    let found = calls(
        "nearest_per_caller",
        &[
            ("left/run.go", &left),
            ("left/t.go", &format!("package left\n{method}")),
            ("right/run.go", &right),
            ("right/t.go", &format!("package right\n{method}")),
        ],
    );
    for side in ["left", "right"] {
        let own = format!("proj.{side}.run.Run -CALLS-> proj.{side}.t.T.NearestOf [heuristic]");
        assert!(has(&found, &own), "{own}: {:?}", edges(&found));
    }
    assert_eq!(edges(&found).len(), 2, "{:?}", edges(&found));
}

#[test]
fn a_bare_call_takes_no_method_from_a_name_listed_for_a_selector() {
    // Both calls ask for the same name, the selector first: what it may name
    // is not what the bare call may.
    let found = calls(
        "bare_beside_selector",
        &[
            (
                "app/run.go",
                "package app\nimport \"example.com/m/lib\"\nfunc Run() {\n\tn := 1\n\tx := Unknown[n]\n\tx.OnlyAMethod()\n\tOnlyAMethod()\n}\n",
            ),
            (
                "lib/t.go",
                "package lib\ntype T struct{}\nfunc (t T) OnlyAMethod() {}\n",
            ),
        ],
    );
    assert_eq!(
        edges(&found),
        ["proj.app.run.Run -CALLS-> proj.lib.t.T.OnlyAMethod [heuristic]"]
    );
}

#[test]
fn a_package_member_is_one_level_down_in_that_package_alone() {
    let caller = |member: &str| {
        format!("package app\nimport \"example.com/m/util\"\nfunc {member}Run() {{ util.{member}() }}\n")
    };
    let (own, deeper, beside, held, twice) = (
        caller("Own"),
        caller("Deeper"),
        caller("Beside"),
        caller("Held"),
        caller("Twice"),
    );
    let found = calls(
        "member_of_the_package",
        &[
            ("app/own.go", &own),
            ("app/deeper.go", &deeper),
            ("app/beside.go", &beside),
            ("app/held.go", &held),
            ("app/twice.go", &twice),
            (
                "util/u.go",
                "package util\nfunc Own() {}\nfunc Twice() {}\ntype T struct{}\nfunc (t T) Held() {}\n",
            ),
            ("util/a.go", "package util\nfunc Twice() {}\n"),
            ("util/deep/d.go", "package deep\nfunc Deeper() {}\n"),
            ("utility/b.go", "package utility\nfunc Beside() {}\n"),
        ],
    );
    let from = |start: &str| -> Vec<String> {
        edges(&found)
            .into_iter()
            .filter(|edge| edge.starts_with(&format!("proj.app.{start}Run -CALLS->")))
            .collect()
    };
    assert_eq!(
        from("own.Own"),
        ["proj.app.own.OwnRun -CALLS-> proj.util.u.Own [exact]"]
    );
    // Held by two files, so a guess, with an edge to each.
    assert_eq!(
        from("twice.Twice"),
        [
            "proj.app.twice.TwiceRun -CALLS-> proj.util.a.Twice [heuristic]",
            "proj.app.twice.TwiceRun -CALLS-> proj.util.u.Twice [heuristic]"
        ]
    );
    for not_a_member in ["deeper.Deeper", "beside.Beside", "held.Held"] {
        let edge = from(not_a_member);
        assert!(
            edge.iter().all(|edge| edge.ends_with("[heuristic]")),
            "{edge:?}"
        );
    }
}

/// How often the walk of `text` did `work` (`walk::count_work`).
fn work_done(work: &str, text: &str) -> usize {
    let key = super::walk::source_key(text.as_bytes());
    super::walk::WORK_DONE
        .lock()
        .unwrap()
        .iter()
        .filter(|done| **done == (work, key))
        .count()
}

/// Two functions of `count` statements each that name no function, one of
/// which calls the other.
fn long_functions(package: &str, count: usize) -> String {
    let statements = |name: &str| -> String {
        (0..count)
            .map(|at| format!("\t{name}{at} := []int{{{at}, n}}\n\t_ = {name}{at}\n"))
            .collect()
    };
    format!(
        "package {package}\n\nfunc Help(n int) {{\n{}}}\n\nfunc Run(n int) {{\n{}\tHelp(n)\n}}\n",
        statements("left"),
        statements("right")
    )
}

#[test]
fn a_site_is_read_for_an_edge_not_for_every_node() {
    let text = long_functions("sites", 40);
    let found = calls("site_per_edge", &[("sites.go", &text)]);
    assert_eq!(
        edges(&found),
        ["proj.sites.Run -CALLS-> proj.sites.Help [exact]"]
    );
    assert_eq!(work_done("site", &text), 1);
}

#[test]
fn a_caller_s_own_scope_is_walked_once_for_its_references() {
    // The module's references, then its two functions and the module as
    // callers: one walk each.
    let text = long_functions("scopes", 3);
    calls("scope_walked_once", &[("scopes.go", &text)]);
    assert_eq!(work_done("scope", &text), 4);
}

#[test]
fn a_caller_s_local_names_are_collected_once() {
    let text = long_functions("bindings", 3);
    calls("bindings_once", &[("bindings.go", &text)]);
    assert_eq!(work_done("bindings", &text), 3);
}

/// Each edge from `start` as `-rel-> end @line:col`, the site it stands at.
fn sites(found: &Calls, start: &str) -> Vec<String> {
    rows(found)
        .iter()
        .filter(|row| row.start.1 == start)
        .map(|row| {
            format!(
                "-{}-> {} @{}:{}",
                row.rel_type,
                row.end.1,
                text(row, "line").unwrap_or_default(),
                text(row, "col").unwrap_or_default()
            )
        })
        .collect()
}

#[test]
fn each_reference_stands_at_its_own_value_not_at_the_node_around_it() {
    let found = calls(
        "sites_of_references",
        &[(
            "m.go",
            "package m\n\
             type S struct{ f func() }\n\
             func Help() {}\n\
             func Run(n int) func() {\n\
             \tg := Help\n\
             \t_ = S{f: Help}\n\
             \t_ = []func(){Help}\n\
             \tHelp()\n\
             \tn = n + 1\n\
             \treturn Help\n\
             }\n",
        )],
    );
    assert_eq!(
        sites(&found, "proj.m.Run"),
        [
            "-REFERENCES-> proj.m.Help @5:6",
            "-REFERENCES-> proj.m.Help @10:8",
            "-REFERENCES-> proj.m.Help @7:14",
            "-REFERENCES-> proj.m.Help @6:10",
            "-INSTANTIATES-> proj.m.S @6:5",
            "-CALLS-> proj.m.Help @8:1",
        ]
    );
}

#[test]
fn a_nested_declaration_s_references_are_not_its_holder_s() {
    // `type`s and functions are scopes of their own; a function literal is not.
    let found = calls(
        "nested_scopes",
        &[(
            "m.go",
            "package m\n\
             func Help() {}\n\
             var table = []func(){Help}\n\
             func Run() {\n\
             \tinner := func() { g := Help; _ = g }\n\
             \tinner()\n\
             }\n",
        )],
    );
    assert_eq!(
        sites(&found, "proj.m.Run"),
        ["-REFERENCES-> proj.m.Help @5:24"]
    );
    assert_eq!(sites(&found, "proj.m"), ["-REFERENCES-> proj.m.Help @3:21"]);
}

#[test]
fn a_file_chooses_a_name_s_nearest_definition_once() {
    // Every call here has typed locals, which the resolver's memo of a whole
    // answer leaves out; the choice by name alone reads none of them.
    let bodies: String = (0..10)
        .map(|at| {
            format!(
                "func Run{at}(n int, s string) {{\n\tx := Unknown[n]\n\tx.ChosenOnce()\n\tx.ChosenOnce()\n}}\n"
            )
        })
        .collect();
    let found = calls(
        "chosen_once",
        &[
            (
                "chosen/run.go",
                &format!("package chosen\nimport \"example.com/m/lib\"\n{bodies}"),
            ),
            (
                "lib/t.go",
                "package lib\ntype T struct{}\nfunc (t T) ChosenOnce() {}\n",
            ),
        ],
    );
    let expected = "-CALLS-> proj.lib.t.T.ChosenOnce [heuristic]";
    assert_eq!(
        edges(&found)
            .iter()
            .filter(|edge| edge.ends_with(expected))
            .count(),
        20,
        "{:?}",
        edges(&found)
    );
    let chosen = super::resolve::NAMES_CHOSEN
        .lock()
        .unwrap()
        .iter()
        .filter(|(module, name)| module == "proj.chosen.run" && name == "ChosenOnce")
        .count();
    assert_eq!(chosen, 1);
}

#[test]
fn a_repeated_choice_is_still_the_guess_it_was() {
    // The second call takes the first's choice, and must not pass for exact;
    // nor may a call that finds nothing leave its verdict on the next.
    let found = calls(
        "repeated_choice",
        &[
            (
                "app/run.go",
                "package app\nimport \"example.com/m/lib\"\nfunc Own() {}\nfunc Run(n int) {\n\tx := Unknown[n]\n\tx.Repeated()\n\tOwn()\n\tx.Repeated()\n\tx.Nowhere()\n\tOwn()\n}\n",
            ),
            (
                "lib/t.go",
                "package lib\ntype T struct{}\nfunc (t T) Repeated() {}\n",
            ),
        ],
    );
    let by_name = "proj.app.run.Run -CALLS-> proj.lib.t.T.Repeated [heuristic]";
    let own = "proj.app.run.Run -CALLS-> proj.app.run.Own [exact]";
    assert_eq!(edges(&found), [by_name, own, by_name, own]);
}

#[test]
fn a_call_stands_at_itself_after_the_functions_it_passes() {
    // `Help` is read, and its own edge written, before the call's.
    let found = calls(
        "site_after_arguments",
        &[(
            "m.go",
            "package m\n\
             func Help() {}\n\
             func Take(f func()) {}\n\
             func Run() {\n\
             \tTake(Help)\n\
             }\n",
        )],
    );
    assert_eq!(
        sites(&found, "proj.m.Run"),
        [
            "-REFERENCES-> proj.m.Help @5:6",
            "-CALLS-> proj.m.Take @5:1",
        ]
    );
}

#[test]
fn a_definition_a_function_holds_gives_way_to_one_no_function_does() {
    // Another language's function `T` holds the methods of a Go receiver no
    // file declares: nearer to `Use`, and named from there only where
    // nothing else is.
    let found = calls_holding(
        2,
        "held_by_a_function",
        &[
            (
                "app/run.go",
                "package app\nfunc (T) Inner() {}\nfunc (T) Only() {}\n",
            ),
            (
                "app/use.go",
                "package app\nimport \"example.com/m/lib/far\"\nfunc Use(n int) {\n\tx := Unknown[n]\n\tx.Inner()\n\tx.Only()\n}\n",
            ),
            (
                "lib/far/t.go",
                "package far\ntype T struct{}\nfunc (t T) Inner() {}\n",
            ),
        ],
        &SiteFacts::default(),
        &[("proj.app.run.T", "Function")],
    );
    assert_eq!(
        edges(&found),
        [
            "proj.app.use.Use -CALLS-> proj.lib.far.t.T.Inner [heuristic]",
            "proj.app.use.Use -CALLS-> proj.app.run.T.Only [heuristic]",
        ]
    );
}

#[test]
fn definitions_as_far_from_a_call_go_by_name() {
    // The two of `AsFar` stand four parts from the caller, one of them by its
    // own depth. The two of `Beside` do too, and the first by name is another
    // language's, listed after Go's own.
    let found = calls_holding(
        2,
        "as_far",
        &[
            ("m/p/q/r.go", "package q\nfunc AsFar() {}\n"),
            ("a/f.go", "package a\nfunc AsFar() {}\nfunc Beside() {}\n"),
            (
                "m/b/c/run.go",
                "package c\nfunc Run() {\n\tAsFar()\n\tBeside()\n}\n",
            ),
        ],
        &SiteFacts::default(),
        &[("proj.A.f.Beside", "Function")],
    );
    assert_eq!(
        edges(&found),
        [
            "proj.m.b.c.run.Run -CALLS-> proj.a.f.AsFar [heuristic]",
            "proj.m.b.c.run.Run -CALLS-> proj.A.f.Beside [heuristic]",
        ]
    );
}
