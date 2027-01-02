//! Go's definitions end to end: files read on the pool, folded in walk
//! order and their receiver methods placed, on the corners pass 2 meets.
//! `codebase_rag/tests/test_go_engine_index.py` holds the whole index to
//! Python's registries on these and on every Go snippet the tests write.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use super::super::facts::Groups;
use super::super::imports::ModulePath;
use super::super::{GoRead, AFTER_READING, GO_LANGUAGE};
use super::MethodSpec;
use crate::engine::ignore::IgnoreRules;
use crate::engine::merge::{Held, Label, NamingInputs, NamingRules, ProjectIndex};
use crate::engine::tests::Scratch;
use crate::engine::Engine;
use crate::trees::tests::rules;
use crate::trees::Rules;

const PROJECT: &str = "proj";
const MODULE_PATH: &str = "example.com/m";

fn naming() -> NamingRules {
    NamingRules::new(
        vec![
            (".go".to_owned(), GO_LANGUAGE.to_owned()),
            (".py".to_owned(), "python".to_owned()),
        ],
        &[],
        Vec::new(),
        ".d.",
        vec!["__init__.py".to_owned()],
        ".ipynb".to_owned(),
    )
}

/// `files` written under a fresh folder, in this order, then indexed on
/// `threads` threads with `go.mod`'s module path at the root.
fn index_on(threads: usize, name: &str, files: &[(&str, &str)]) -> ProjectIndex {
    let scratch = Scratch::new(name);
    for (rel, text) in files {
        let path = scratch.0.join(rel);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, text).unwrap();
    }
    fs::write(scratch.0.join("go.mod"), format!("module {MODULE_PATH}\n")).unwrap();
    indexed(threads, &scratch.0, files)
}

fn indexed(threads: usize, root: &Path, files: &[(&str, &str)]) -> ProjectIndex {
    indexed_holding(threads, root, files, Vec::new())
}

fn indexed_holding(
    threads: usize,
    root: &Path,
    files: &[(&str, &str)],
    held: Vec<Held>,
) -> ProjectIndex {
    let claims = files
        .iter()
        .enumerate()
        .map(|(at, (rel, _))| {
            let language = if rel.ends_with(".go") {
                GO_LANGUAGE
            } else {
                "python"
            };
            (at, (*rel).to_owned(), language.to_owned())
        })
        .collect();
    let rules = IgnoreRules::new([""; 0], [""; 0]);
    let naming = naming();
    let inputs = NamingInputs {
        root,
        project_name: PROJECT,
        rules: &rules,
        naming: &naming,
        dot_suffix: false,
    };
    let module_paths = [ModulePath {
        module_path: MODULE_PATH.to_owned(),
        dotted: String::new(),
        anchor: root.to_owned(),
    }];
    Engine::new(threads)
        .unwrap()
        .go_index(claims, &inputs, &module_paths, held)
        .unwrap()
}

fn index(name: &str, files: &[(&str, &str)]) -> ProjectIndex {
    index_on(1, name, files)
}

/// Each definition and its label, in the order registered.
fn definitions(index: &ProjectIndex) -> Vec<(String, Label)> {
    index
        .registry
        .registered()
        .iter()
        .map(|entry| (entry.qualified_name.clone(), entry.label))
        .collect()
}

fn named(index: &ProjectIndex, name: &str) -> Vec<String> {
    index.registry.named(name).cloned().collect()
}

fn method<'a>(index: &'a ProjectIndex, qn: &str) -> &'a MethodSpec {
    index
        .go
        .methods
        .get(qn)
        .unwrap_or_else(|| panic!("no method {qn}"))
}

fn strings(values: &[&str]) -> Vec<String> {
    values.iter().map(|value| (*value).to_owned()).collect()
}

#[test]
fn functions_come_before_types_and_methods_wait_for_stage_6() {
    let index = index(
        "go-order",
        &[(
            "a.go",
            "package a\n\ntype T struct{}\n\nfunc (t T) M() {}\n\nfunc F() {}\n\n\
             type I interface {\n\tN(x int) string\n}\n",
        )],
    );

    assert_eq!(
        definitions(&index),
        [
            ("proj.a.F".to_owned(), Label::Function),
            ("proj.a.T".to_owned(), Label::Class),
            ("proj.a.I".to_owned(), Label::Interface),
            ("proj.a.I.N".to_owned(), Label::Method),
            ("proj.a.T.M".to_owned(), Label::Method),
        ]
    );
    assert_eq!(index.go.packages["proj.a"], "a");
    let spec = method(&index, "proj.a.I.N");
    assert_eq!(spec.signature.params, strings(&["int"]));
    assert_eq!(spec.signature.results, strings(&["string"]));
    assert_eq!(spec.package, ".:a");
    assert_eq!(spec.file, "a.go");
}

#[test]
fn generics_name_their_base_type() {
    let index = index(
        "go-generics",
        &[(
            "box.go",
            "package box\n\ntype Box[T any] struct{ v T }\n\n\
             type Pair[K comparable, V any] = struct{ k K; v V }\n\n\
             type Number interface{ ~int | ~float64 }\n\n\
             func New[T any](v T) *Box[T] { return &Box[T]{v} }\n\n\
             func (b *Box[T]) Get() T { return b.v }\n\n\
             func (b Box[T]) Map(f func(T) T, rest ...T) (out Box[T], ok bool) { return }\n",
        )],
    );

    let labels: BTreeMap<String, Label> = definitions(&index).into_iter().collect();
    assert_eq!(labels["proj.box.Box"], Label::Class);
    // An alias of a struct is a struct, as `determine_node_type` reads it.
    assert_eq!(labels["proj.box.Pair"], Label::Class);
    // A constraint is an interface with no method.
    assert_eq!(labels["proj.box.Number"], Label::Interface);
    assert_eq!(labels["proj.box.Box.Get"], Label::Method);
    assert_eq!(index.go.return_types["proj.box.New"], "Box");
    let map = method(&index, "proj.box.Box.Map");
    assert_eq!(map.signature.params, strings(&["func(T) T", "...T"]));
    assert_eq!(map.signature.results, strings(&["Box[T]", "bool"]));
}

#[test]
fn embedded_fields_and_interfaces_are_no_parents_yet() {
    let index = index(
        "go-embeds",
        &[(
            "shape.go",
            "package shape\n\nimport \"io\"\n\n\
             type Base struct{ ID int }\n\n\
             type Square struct {\n\tBase\n\t*io.PipeReader\n\tSide int\n}\n\n\
             type Shape interface{ Area() float64 }\n\n\
             type Solid interface {\n\tShape\n\tio.Reader\n\tVolume() float64\n}\n",
        )],
    );

    // The link records an interface's embeds as its parents (step 6);
    // until then every type is assigned none, as class ingest assigns them.
    for class_qn in ["Base", "Square", "Shape", "Solid"] {
        assert_eq!(
            index.parents[&format!("proj.shape.{class_qn}")],
            Vec::<String>::new()
        );
    }
    assert_eq!(named(&index, "Volume"), ["proj.shape.Solid.Volume"]);
    assert!(named(&index, "Reader").is_empty());
    assert_eq!(
        index.imports["proj.shape"],
        [("io".to_owned(), "io".to_owned())]
    );
}

#[test]
fn pointer_and_value_receivers_find_their_type_in_the_package() {
    let index = index(
        "go-receivers",
        &[
            ("p/methods.go", "package p\n\nfunc (s *S) Ptr() {}\n\nfunc (s S) Val() {}\n\nfunc (o Other) X() {}\n"),
            ("p/types.go", "package p\n\ntype S struct{}\n"),
            ("q/other.go", "package q\n\ntype Other struct{}\n"),
            ("p/fixture_test.go", "package p\n\ntype Fixture struct{}\n"),
            ("p/uses.go", "package p\n\nfunc (f Fixture) Use() {}\n"),
            ("p/uses_test.go", "package p\n\nfunc (f Fixture) Check() {}\n"),
        ],
    );

    let labels: BTreeMap<String, Label> = definitions(&index).into_iter().collect();
    assert!(labels.contains_key("proj.p.types.S.Ptr"));
    assert!(labels.contains_key("proj.p.types.S.Val"));
    // Another folder's type is another package's: the same file's name.
    assert!(labels.contains_key("proj.p.methods.Other.X"));
    // A test file's type is seen from test files only.
    assert!(labels.contains_key("proj.p.uses.Fixture.Use"));
    assert!(labels.contains_key("proj.p.fixture_test.Fixture.Check"));
    let spec = method(&index, "proj.p.types.S.Ptr");
    assert_eq!(
        (spec.package.as_str(), spec.file.as_str()),
        ("p:p", "p/methods.go")
    );
}

#[test]
fn a_package_clause_parts_one_folder_in_two() {
    let index = index(
        "go-clauses",
        &[
            ("p/a.go", "package p\n\ntype T struct{}\n"),
            ("p/a_ext_test.go", "package p_test\n\nfunc (t T) M() {}\n"),
        ],
    );

    assert!(definitions(&index)
        .iter()
        .any(|(qn, _)| qn == "proj.p.a_ext_test.T.M"));
    assert_eq!(index.go.packages["proj.p.a_ext_test"], "p_test");
}

#[test]
fn build_variant_pairs_keep_each_files_declaration() {
    let index = index(
        "go-index-variants",
        &[
            ("v/t.go", "package v\n\ntype T struct{}\n"),
            ("v/m_linux.go", "package v\n\nfunc (T) M() {}\n"),
            ("v/m_windows.go", "package v\n\nfunc (T) M() {}\n"),
            ("v/m_darwin.go", "package v\n\nfunc (T) M() {}\n"),
            ("v/u_linux.go", "package v\n\ntype U struct{}\n"),
            ("v/u_windows.go", "package v\n\ntype U struct{}\n"),
            ("v/w_windows.go", "package v\n\nfunc (U) W() {}\n"),
            ("v/x.go", "package v\n\nfunc (U) X() {}\n"),
        ],
    );

    // One natural name, one line and column, three files: the first takes
    // it plain, the second its `@line`, the third a column slot past every
    // real one (#3360).
    assert_eq!(
        named(&index, "M"),
        ["proj.v.t.T.M", "proj.v.t.T.M@3", "proj.v.t.T.M@3_10000"]
    );
    // The variant a build compiling the method's file holds; the first by
    // name when every build does.
    assert_eq!(named(&index, "W"), ["proj.v.u_windows.U.W"]);
    assert_eq!(named(&index, "X"), ["proj.v.u_linux.U.X"]);
    assert_eq!(canonical(&index, "v/m_linux.go"), "linux");
    assert_eq!(canonical(&index, "v/t.go"), "<always>");
}

fn canonical(index: &ProjectIndex, rel: &str) -> String {
    super::super::builds::canonical_text(&index.go.builds[rel])
}

#[test]
fn a_receiver_method_is_found_at_its_declaration_and_its_name() {
    // The second build's copy is `T.M@3`: found at `func` too, where the call
    // pass looks a body's caller up, it is not rebuilt as the first's `T.M`
    // from its receiver (#3951, Python's #3952).
    let index = index(
        "go-index-variant-locations",
        &[
            ("v/t.go", "package v\n\ntype T struct{}\n"),
            ("v/m_linux.go", "package v\n\nfunc (T) M() {}\n"),
            ("v/m_windows.go", "package v\n\nfunc (T) M() {}\n"),
        ],
    );

    for (module, qn) in [
        ("proj.v.m_linux", "proj.v.t.T.M"),
        ("proj.v.m_windows", "proj.v.t.T.M@3"),
    ] {
        let found: BTreeMap<(usize, usize), (&str, Label, Option<&str>)> = index
            .go
            .locations
            .iter()
            .filter(|((held, _, _), _)| held == module)
            .map(|((_, line, column), location)| {
                (
                    (*line, *column),
                    (
                        location.qualified_name.as_str(),
                        location.label,
                        location.container.as_deref(),
                    ),
                )
            })
            .collect();
        let method = (qn, Label::Method, Some("proj.v.t.T"));
        assert_eq!(found, BTreeMap::from([((3, 0), method), ((3, 9), method)]));
    }
}

#[test]
fn init_and_blank_identifiers_register_as_written() {
    let index = index(
        "go-init",
        &[(
            "i.go",
            "package i\n\nimport _ \"embed\"\n\nvar _ = 1\n\nfunc init() {}\n\nfunc init() {}\n\n\
             func _() {}\n\nfunc _() {}\n\ntype _ struct{}\n",
        )],
    );

    assert_eq!(
        definitions(&index),
        [
            ("proj.i.init".to_owned(), Label::Function),
            ("proj.i.init@9".to_owned(), Label::Function),
            ("proj.i._".to_owned(), Label::Function),
            ("proj.i._@13".to_owned(), Label::Function),
            ("proj.i._@15".to_owned(), Label::Class),
        ]
    );
    // Found by the name it took and by its own.
    assert_eq!(named(&index, "init"), ["proj.i.init", "proj.i.init@9"]);
    assert_eq!(named(&index, "init@9"), ["proj.i.init@9"]);
    assert_eq!(
        index.imports["proj.i"],
        [("embed".to_owned(), "embed".to_owned())]
    );
}

#[test]
fn cgo_and_the_other_import_forms_bind_as_written() {
    let index = index(
        "go-imports",
        &[
            (
                "c.go",
                "package c\n\n// #include <stdio.h>\nimport \"C\"\n\nimport (\n\t. \"strings\"\n\t\
                 f \"fmt\"\n\t\"fmt\"\n\t\"example.com/m/lib/inner\"\n\t\"example.com/m\"\n\t\
                 `raw/path`\n\t\"github.com/x/y\"\n)\n",
            ),
            ("lib/inner/x.go", "package inner\n"),
            ("root.go", "package m\n"),
        ],
    );

    assert_eq!(
        index.imports["proj.c"],
        [
            ("C".to_owned(), "C".to_owned()),
            (".strings".to_owned(), "strings".to_owned()),
            ("f".to_owned(), "fmt".to_owned()),
            ("fmt".to_owned(), "fmt".to_owned()),
            ("inner".to_owned(), "proj.lib.inner".to_owned()),
            ("m".to_owned(), PROJECT.to_owned()),
            ("y".to_owned(), "github.com/x/y".to_owned()),
        ]
    );
    // Every module read gets its map, an empty one too.
    assert!(index.imports["proj.root"].is_empty());
}

#[test]
fn a_free_functions_first_result_is_recorded_under_the_name_it_asked_for() {
    let index = index(
        "go-results",
        &[(
            "r.go",
            "package r\n\nimport \"example.com/m/model\"\n\n\
             func A() (*model.Item, error) { return nil, nil }\n\n\
             func B() []Thing { return nil }\n\n\
             func C() (n int) { return }\n\n\
             func D() map[string]int { return nil }\n\n\
             func E() int { return 0 }\n\nfunc E() string { return \"\" }\n",
        )],
    );

    let results = &index.go.return_types;
    assert_eq!(results["proj.r.A"], "model.Item");
    assert!(!results.contains_key("proj.r.B"));
    assert_eq!(results["proj.r.C"], "int");
    assert!(!results.contains_key("proj.r.D"));
    // The duplicate's result lands on the plain name, as pass 2 records it.
    assert_eq!(results["proj.r.E"], "string");
    assert!(!results.contains_key("proj.r.E@15"));
}

#[test]
fn a_local_type_and_a_recovered_function_are_the_modules() {
    let index = index(
        "go-local",
        &[(
            "l.go",
            "package l\n\nfunc f() {\n\ttype local struct{}\n\t_ = local{}\n}\n\nfunc (\n",
        )],
    );

    let found: Vec<String> = definitions(&index).into_iter().map(|(qn, _)| qn).collect();
    assert!(found.contains(&"proj.l.f".to_owned()));
    assert!(found.contains(&"proj.l.local".to_owned()));
}

#[test]
fn a_file_that_cannot_be_read_claims_nothing() {
    let scratch = Scratch::new("go-unread");
    fs::write(scratch.0.join("go.mod"), format!("module {MODULE_PATH}\n")).unwrap();
    fs::write(scratch.0.join("a.go"), "package a\n\nfunc F() {}\n").unwrap();
    fs::create_dir_all(scratch.0.join("dir.go")).unwrap();

    let index = indexed(
        1,
        &scratch.0,
        &[("a.go", ""), ("gone.go", ""), ("dir.go", "")],
    );

    assert_eq!(index.modules.keys().collect::<Vec<_>>(), ["proj.a"]);
}

#[test]
fn a_file_that_cannot_be_read_is_named_unreadable() {
    // Parsed by the run, out of reach when the index reads it: its rows are
    // missing, so it is named for the run to mark (#3959 review).
    let scratch = Scratch::new("go-unread-named");
    fs::write(scratch.0.join("go.mod"), format!("module {MODULE_PATH}\n")).unwrap();
    fs::write(scratch.0.join("a.go"), "package a\n\nfunc F() {}\n").unwrap();
    fs::write(scratch.0.join("b.go"), "package a\n\nfunc {\n").unwrap();
    fs::create_dir_all(scratch.0.join("dir.go")).unwrap();

    let index = indexed(
        2,
        &scratch.0,
        &[("dir.go", ""), ("a.go", ""), ("gone.go", ""), ("b.go", "")],
    );

    // Walk order; a file read whatever its parse is not among them.
    assert_eq!(index.go.unreadable, ["dir.go", "gone.go"]);
    assert!(index.modules.contains_key("proj.b"));
}

#[test]
fn the_index_is_the_same_on_any_number_of_threads() {
    let mut files: Vec<(String, String)> = Vec::new();
    for package in 0..6 {
        for file in 0..5 {
            files.push((
                format!("p{package}/f{file}.go"),
                format!(
                    "package p{package}\n\nimport \"example.com/m/p{}\"\n\n\
                     type T{file} struct{{}}\n\nfunc (t *T{}) M() {{}}\n\nfunc F() int {{ return 0 }}\n",
                    (package + 1) % 6,
                    (file + 1) % 5,
                ),
            ));
        }
    }
    let files: Vec<(&str, &str)> = files
        .iter()
        .map(|(a, b)| (a.as_str(), b.as_str()))
        .collect();
    let one = index_on(1, "go-threads-1", &files);

    assert!(one.registry.registered().len() > 80);
    for threads in [2, 3, 8, 0] {
        assert_eq!(
            index_on(threads, &format!("go-threads-{threads}"), &files),
            one
        );
    }
}

#[test]
fn a_wide_source_is_read_as_the_utf_8_it_holds() {
    let scratch = Scratch::new("go-wide");
    fs::write(scratch.0.join("go.mod"), format!("module {MODULE_PATH}\n")).unwrap();
    let text = "package w\n\nfunc Caf\u{e9}() {}\n";
    let utf16le: Vec<u8> = [0xff, 0xfe]
        .into_iter()
        .chain(text.encode_utf16().flat_map(u16::to_le_bytes))
        .collect();
    let utf32be: Vec<u8> = [0, 0, 0xfe, 0xff]
        .into_iter()
        .chain(text.chars().flat_map(|c| u32::from(c).to_be_bytes()))
        .collect();
    // One byte short of a code unit: parsed as the bytes it is.
    let mut odd = utf16le.clone();
    odd.pop();
    for (name, bytes) in [("a.go", &utf16le), ("b.go", &utf32be), ("c.go", &odd)] {
        fs::write(scratch.0.join(name), bytes).unwrap();
    }

    let index = indexed(1, &scratch.0, &[("a.go", ""), ("b.go", ""), ("c.go", "")]);

    assert_eq!(
        named(&index, "Caf\u{e9}"),
        ["proj.a.Caf\u{e9}", "proj.b.Caf\u{e9}"]
    );
    assert_eq!(index.go.packages.get("proj.c"), None);
}

#[test]
fn nothing_is_read_of_a_binary_file() {
    let scratch = Scratch::new("go-binary");
    fs::write(scratch.0.join("go.mod"), format!("module {MODULE_PATH}\n")).unwrap();
    let text = b"package w\n\nfunc Named() {}\n".to_vec();
    // Of text a NUL byte alone makes no binary file, nor does a byte that is
    // not UTF-8.
    let nul = [text.as_slice(), b"// \0\n"].concat();
    let latin = [text.as_slice(), b"// \xe9\n"].concat();
    let binary = [text.as_slice(), b"// \0\xe9\n"].concat();
    for (name, bytes) in [("a.go", &nul), ("b.go", &latin), ("c.go", &binary)] {
        fs::write(scratch.0.join(name), bytes).unwrap();
    }

    let index = indexed(1, &scratch.0, &[("a.go", ""), ("b.go", ""), ("c.go", "")]);

    assert_eq!(named(&index, "Named"), ["proj.a.Named", "proj.b.Named"]);
    assert_eq!(index.go.packages.get("proj.c"), None);
}

#[test]
fn of_two_modules_of_one_path_the_one_holding_the_package_wins() {
    // A stub `go.mod` that pins a dependency declares the module path the
    // real tree does (#941): an import binds the folder that holds its
    // package, and a module's root only where a package there is not `main`.
    let scratch = Scratch::new("go-two-modules");
    let root = &scratch.0;
    for (rel, text) in [
        ("stub/main.go", "package main\n"),
        ("real/lib.go", "package lib\n"),
        ("real/pkg/p.go", "package pkg\n"),
        ("a.go", "package a\n\nimport (\n\t\"example.com/m\"\n\t\"example.com/m/pkg\"\n\t\"example.com/m/gone\"\n)\n"),
    ] {
        let path = root.join(rel);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, text).unwrap();
    }
    let rules = IgnoreRules::new([""; 0], [""; 0]);
    let naming = naming();
    let inputs = NamingInputs {
        root,
        project_name: PROJECT,
        rules: &rules,
        naming: &naming,
        dot_suffix: false,
    };
    let module = |dotted: &str| ModulePath {
        module_path: MODULE_PATH.to_owned(),
        dotted: dotted.to_owned(),
        anchor: root.join(dotted),
    };
    let claims = vec![(0, "a.go".to_owned(), GO_LANGUAGE.to_owned())];

    let index = Engine::new(1)
        .unwrap()
        .go_index(
            claims,
            &inputs,
            &[module("stub"), module("real")],
            Vec::new(),
        )
        .unwrap();

    assert_eq!(
        index.imports["proj.a"],
        [
            ("m".to_owned(), "proj.real".to_owned()),
            ("pkg".to_owned(), "proj.real.pkg".to_owned()),
            // Neither holds it: the first of the longest.
            ("gone".to_owned(), "proj.stub.gone".to_owned()),
        ]
    );
}

fn held(qualified_name: &str, natural: &str, (line, column): (usize, usize)) -> Held {
    Held {
        qualified_name: qualified_name.to_owned(),
        natural: natural.to_owned(),
        line,
        column,
        origin: None,
    }
}

#[test]
fn a_name_another_language_holds_leaves_go_its_line() {
    // `Core.cs`'s `namespace Util { class Helper {} }` holds what Go's
    // `func Helper` of `Core/Util.go` asks for (#3944 review).
    let files = [("Core/Util.go", "package util\n\nfunc Helper() {}\n")];
    let scratch = Scratch::new("go-index-held");
    let path = scratch.0.join(files[0].0);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(&path, files[0].1).unwrap();
    fs::write(scratch.0.join("go.mod"), format!("module {MODULE_PATH}\n")).unwrap();
    let helper = format!("{PROJECT}.Core.Util.Helper");

    let index = indexed_holding(1, &scratch.0, &files, vec![held(&helper, &helper, (0, 0))]);

    let taken = format!("{helper}@3");
    assert_eq!(definitions(&index), [(taken.clone(), Label::Function)]);
    // The holder is neither registered nor found by name here.
    assert_eq!(named(&index, "Helper"), [taken]);
    assert_eq!(index.registry.label(&helper), None);
}

/// The read and fold `Engine::go_index_read` takes, for `files` under
/// `root`: the Go files of `ahead` read first (`Engine::go_read`), the rest
/// at the fold.
fn folded_after_reading(
    threads: usize,
    root: &Path,
    files: &[(&str, &str)],
    ahead: &[&str],
) -> ProjectIndex {
    let engine = Engine::new(threads).unwrap();
    let ahead: Vec<String> = ahead.iter().map(|rel| (*rel).to_owned()).collect();
    let read = engine.go_read(root, &ahead, None, None, Groups::default());
    let claims = files
        .iter()
        .enumerate()
        .map(|(at, (rel, _))| (at, (*rel).to_owned(), GO_LANGUAGE.to_owned()))
        .collect();
    let rules = IgnoreRules::new([""; 0], [""; 0]);
    let naming = naming();
    let inputs = NamingInputs {
        root,
        project_name: PROJECT,
        rules: &rules,
        naming: &naming,
        dot_suffix: false,
    };
    let module_paths = [ModulePath {
        module_path: MODULE_PATH.to_owned(),
        dotted: String::new(),
        anchor: root.to_owned(),
    }];
    engine
        .go_index_read(
            &read,
            claims,
            &inputs,
            &module_paths,
            Vec::new(),
            (None, None, Groups::default()),
        )
        .unwrap()
}

/// A package across two files, a receiver method placed across them, and
/// an interface with its method specs.
const READ_AHEAD: [(&str, &str); 3] = [
    (
        "p/t.go",
        "package p\n\ntype T struct{ n int }\n\nfunc New() *T { return &T{} }\n",
    ),
    (
        "p/m.go",
        "package p\n\nfunc (t *T) M(k int) int { return k }\n\nfunc New() {}\n",
    ),
    (
        "p/i.go",
        "package p\n\ntype I interface {\n\tM(int) int\n\tN()\n}\n",
    ),
];

fn written(name: &str, files: &[(&str, &str)]) -> Scratch {
    let scratch = Scratch::new(name);
    for (rel, text) in files {
        let path = scratch.0.join(rel);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, text).unwrap();
    }
    fs::write(scratch.0.join("go.mod"), format!("module {MODULE_PATH}\n")).unwrap();
    scratch
}

#[test]
fn files_read_ahead_fold_into_the_index_one_read_makes() {
    // Python's pass 2 reads no Go file once the engine reads them ahead: the
    // fold at stage 6 takes that read, and makes the index a read of its own
    // makes, on one thread and on several.
    let scratch = written("go-read-ahead", &READ_AHEAD);
    let all: Vec<&str> = READ_AHEAD.iter().map(|(rel, _)| *rel).collect();
    let fresh = indexed(1, &scratch.0, &READ_AHEAD);

    for threads in [1, 2, 4] {
        assert_eq!(
            folded_after_reading(threads, &scratch.0, &READ_AHEAD, &all),
            fresh
        );
    }
}

#[test]
fn a_file_the_read_ahead_left_out_is_read_at_the_fold() {
    let scratch = written("go-read-ahead-part", &READ_AHEAD);

    let index = folded_after_reading(1, &scratch.0, &READ_AHEAD, &["p/m.go"]);

    assert_eq!(index, indexed(1, &scratch.0, &READ_AHEAD));
}

#[test]
fn a_read_ahead_hands_over_each_files_definitions_as_pass_2_registers_them() {
    // What each file's place in pass 2 registers in Python's registry: its
    // functions, then its types, each interface's method specs after it,
    // contained by it and each carrying its file; no receiver method, which
    // stage 6 places.
    let scratch = written("go-read-ahead-definitions", &READ_AHEAD);
    let paths: Vec<String> = READ_AHEAD
        .iter()
        .map(|(rel, _)| (*rel).to_owned())
        .collect();
    let read = Engine::new(1)
        .unwrap()
        .go_read(&scratch.0, &paths, None, None, Groups::default());
    // Each definition's name, label, start, container, and whether another
    // file may declare its natural name again (`per_file`).
    type Summary = (String, Label, (usize, usize), Option<usize>, bool);
    let summary = |path: &str| -> Vec<Summary> {
        read.definitions(path)
            .unwrap()
            .iter()
            .map(|found| {
                (
                    found.name.clone(),
                    found.label,
                    (found.line, found.column),
                    found.container,
                    found.per_file,
                )
            })
            .collect()
    };

    assert_eq!(
        summary("p/t.go"),
        [
            ("New".to_owned(), Label::Function, (5, 0), None, false),
            ("T".to_owned(), Label::Class, (3, 5), None, false),
        ]
    );
    assert_eq!(
        summary("p/m.go"),
        [("New".to_owned(), Label::Function, (5, 0), None, false)]
    );
    assert_eq!(
        summary("p/i.go"),
        [
            ("I".to_owned(), Label::Interface, (3, 5), None, false),
            ("M".to_owned(), Label::Method, (4, 1), Some(0), true),
            ("N".to_owned(), Label::Method, (5, 1), Some(0), true),
        ]
    );
}

#[test]
fn a_file_the_read_ahead_could_not_read_hands_over_nothing_and_claims_nothing() {
    let scratch = written("go-read-ahead-unreadable", &READ_AHEAD[..1]);
    let files = [READ_AHEAD[0], ("p/gone.go", "")];
    let read = Engine::new(1).unwrap().go_read(
        &scratch.0,
        &["p/gone.go".to_owned()],
        None,
        None,
        Groups::default(),
    );
    assert!(read.definitions("p/gone.go").is_none());
    assert!(read.definitions("p/never_read.go").is_none());

    let index = folded_after_reading(1, &scratch.0, &files, &["p/t.go", "p/gone.go"]);

    assert_eq!(index.go.unreadable, ["p/gone.go"]);
    assert!(!index.modules.contains_key("proj.p.gone"));
}

#[test]
fn a_read_ahead_hands_over_the_md5_of_each_file_it_read() {
    // The run holds it against the md5 of the bytes its change scan read,
    // and leaves a file it read other bytes of alone.
    let scratch = written("go-read-ahead-digests", &READ_AHEAD[..1]);
    let read = Engine::new(1).unwrap().go_read(
        &scratch.0,
        &["p/t.go".to_owned(), "p/gone.go".to_owned()],
        None,
        None,
        Groups::default(),
    );

    let expected = crate::engine::md5_bytes(READ_AHEAD[0].1.as_bytes());
    assert_eq!(read.digest("p/t.go"), Some(expected.as_str()));
    assert_eq!(read.digest("p/gone.go"), None);
    assert_eq!(read.digest("p/never_read.go"), None);
}

/// `folded_after_reading`, but the Go files of `ahead` read under
/// `read_root` with `read_rules`, and folded under `root` with `rules`.
fn folded_after_reading_elsewhere(
    root: &Path,
    files: &[(&str, &str)],
    (read_root, ahead): (&Path, &[&str]),
    read_rules: Option<&Rules>,
    rules: Option<&Rules>,
) -> ProjectIndex {
    let ahead: Vec<String> = ahead.iter().map(|rel| (*rel).to_owned()).collect();
    let engine = Engine::new(1).unwrap();
    let read = engine.go_read(read_root, &ahead, read_rules, None, Groups::default());
    folded(&read, root, files, rules)
}

/// `read` folded with `files` under `root`, with `rules`.
fn folded(
    read: &GoRead,
    root: &Path,
    files: &[(&str, &str)],
    rules: Option<&Rules>,
) -> ProjectIndex {
    let engine = Engine::new(1).unwrap();
    let claims = files
        .iter()
        .enumerate()
        .map(|(at, (rel, _))| (at, (*rel).to_owned(), GO_LANGUAGE.to_owned()))
        .collect();
    let ignore = IgnoreRules::new([""; 0], [""; 0]);
    let naming = naming();
    let inputs = NamingInputs {
        root,
        project_name: PROJECT,
        rules: &ignore,
        naming: &naming,
        dot_suffix: false,
    };
    let module_paths = [ModulePath {
        module_path: MODULE_PATH.to_owned(),
        dotted: String::new(),
        anchor: root.to_owned(),
    }];
    engine
        .go_index_read(
            read,
            claims,
            &inputs,
            &module_paths,
            Vec::new(),
            (rules, None, Groups::default()),
        )
        .unwrap()
}

#[test]
fn a_read_of_another_root_is_read_again_at_the_fold() {
    // The same path under another root is another file: folded as read
    // there, its definitions would stand under this root's names.
    let here = [("p/a.go", "package p\n\nfunc Here() {}\n")];
    let there = [("p/a.go", "package p\n\nfunc There() {}\n")];
    let scratch_here = written("go-read-root-here", &here);
    let scratch_there = written("go-read-root-there", &there);

    let index = folded_after_reading_elsewhere(
        &scratch_here.0,
        &here,
        (&scratch_there.0, &["p/a.go"]),
        None,
        None,
    );

    assert_eq!(index, indexed(1, &scratch_here.0, &here));
    assert_eq!(
        definitions(&index),
        [("proj.p.a.Here".to_owned(), Label::Function)]
    );
}

#[test]
fn a_read_for_other_rows_is_read_again_at_the_fold() {
    // Read for the index alone, the files hold no rows and no digests: a
    // fold that asks for rows reads them again, so the rows it says it read
    // are there.
    let scratch = written("go-read-rules", &READ_AHEAD);
    let all: Vec<&str> = READ_AHEAD.iter().map(|(rel, _)| *rel).collect();
    let rules = rules();

    let index = folded_after_reading_elsewhere(
        &scratch.0,
        &READ_AHEAD,
        (&scratch.0, &all),
        None,
        Some(&rules),
    );

    assert!(index.go.props_read);
    assert_eq!(
        index
            .go
            .read_digests
            .keys()
            .map(String::as_str)
            .collect::<Vec<_>>(),
        ["p/i.go", "p/m.go", "p/t.go"]
    );
    assert!(all
        .iter()
        .all(|path| index.go.definition_rows.contains_key(*path)));
}

#[test]
fn a_read_with_other_rules_is_read_again_at_the_fold() {
    // Rows read with one set of rules carry its anchors: a fold asking for
    // another set reads the files again, so the rows it hands over are the
    // ones its own rules make.
    let scratch = written("go-read-other-rules", &READ_AHEAD);
    let all: Vec<&str> = READ_AHEAD.iter().map(|(rel, _)| *rel).collect();
    let read_with = rules();
    let fold_with = Rules {
        anchor_version: "ah2:".into(),
        ..rules()
    };

    let index = folded_after_reading_elsewhere(
        &scratch.0,
        &READ_AHEAD,
        (&scratch.0, &all),
        Some(&read_with),
        Some(&fold_with),
    );

    let fresh = folded_after_reading_elsewhere(
        &scratch.0,
        &READ_AHEAD,
        (&scratch.0, &[]),
        None,
        Some(&fold_with),
    );
    assert_ne!(
        fresh,
        folded_after_reading_elsewhere(
            &scratch.0,
            &READ_AHEAD,
            (&scratch.0, &[]),
            None,
            Some(&read_with),
        )
    );
    assert_eq!(index, fresh);
}

/// Set in the process `a_relative_root_is_read_again_from_another_working_folder`
/// runs itself in.
const MOVED_PROCESS: &str = "CGR_GO_READ_MOVED_PROCESS";

#[test]
fn a_relative_root_is_read_again_from_another_working_folder() {
    // `.` read in one checkout names another once the process moves: the
    // fold reads the files there again instead of folding the first one's
    // definitions under the second one's names. The working folder is the
    // whole process's, and the other tests run beside this one, so the move
    // is made in a process of its own: this test binary, running this test
    // alone.
    let name = concat!(
        module_path!(),
        "::a_relative_root_is_read_again_from_another_working_folder"
    );
    let (_crate, test) = name.split_once("::").unwrap();
    if std::env::var_os(MOVED_PROCESS).is_none() {
        let ran = std::process::Command::new(std::env::current_exe().unwrap())
            .args([test, "--exact", "--test-threads=1"])
            .env(MOVED_PROCESS, "1")
            .output()
            .unwrap();
        let said = String::from_utf8_lossy(&ran.stdout);
        assert!(ran.status.success(), "{said}");
        assert!(said.contains("1 passed"), "{said}");
        return;
    }
    let here = [("p/a.go", "package p\n\nfunc Here() {}\n")];
    let there = [("p/a.go", "package p\n\nfunc There() {}\n")];
    let scratch_here = written("go-read-moved-here", &here);
    let scratch_there = written("go-read-moved-there", &there);
    let started_in = std::env::current_dir().unwrap();
    std::env::set_current_dir(&scratch_there.0).unwrap();
    let read = Engine::new(1).unwrap().go_read(
        Path::new("."),
        &["p/a.go".to_owned()],
        None,
        None,
        Groups::default(),
    );
    std::env::set_current_dir(&scratch_here.0).unwrap();

    let index = folded(&read, Path::new("."), &here, None);

    std::env::set_current_dir(started_in).unwrap();
    assert_eq!(
        definitions(&index),
        [("proj.p.a.Here".to_owned(), Label::Function)]
    );
}

/// Set in the process
/// `a_relative_root_names_the_folder_read_though_the_process_moves_mid_read`
/// runs itself in.
const MOVED_MID_READ_PROCESS: &str = "CGR_GO_READ_MOVED_MID_READ_PROCESS";

/// The folder `moved_once_a_is_read` moves the process to.
static MOVE_TO: OnceLock<PathBuf> = OnceLock::new();

/// `AFTER_READING`: the process moves to `MOVE_TO` once `p/a.go` is read.
fn moved_once_a_is_read(rel_path: &str) {
    if rel_path == "p/a.go" {
        std::env::set_current_dir(MOVE_TO.get().unwrap()).unwrap();
    }
}

#[test]
fn a_relative_root_names_the_folder_read_though_the_process_moves_mid_read() {
    // `.` read in one checkout while the process moves to another between
    // two of its files: the read is of the folder it started in, every file
    // from there, so a fold in the other checkout reads its own files again
    // instead of folding the first one's definitions under its names. The
    // move is made in a process of its own, as above.
    let name = concat!(
        module_path!(),
        "::a_relative_root_names_the_folder_read_though_the_process_moves_mid_read"
    );
    let (_crate, test) = name.split_once("::").unwrap();
    if std::env::var_os(MOVED_MID_READ_PROCESS).is_none() {
        let ran = std::process::Command::new(std::env::current_exe().unwrap())
            .args([test, "--exact", "--test-threads=1"])
            .env(MOVED_MID_READ_PROCESS, "1")
            .output()
            .unwrap();
        let said = String::from_utf8_lossy(&ran.stdout);
        assert!(ran.status.success(), "{said}");
        assert!(said.contains("1 passed"), "{said}");
        return;
    }
    let here = [
        ("p/a.go", "package p\n\nfunc Here() {}\n"),
        ("p/b.go", "package p\n\nfunc HereToo() {}\n"),
    ];
    let there = [
        ("p/a.go", "package p\n\nfunc There() {}\n"),
        ("p/b.go", "package p\n\nfunc ThereToo() {}\n"),
    ];
    let scratch_here = written("go-read-mid-move-here", &here);
    let scratch_there = written("go-read-mid-move-there", &there);
    let started_in = std::env::current_dir().unwrap();
    std::env::set_current_dir(&scratch_here.0).unwrap();
    let read_in = std::path::absolute(".").unwrap();
    MOVE_TO.set(scratch_there.0.clone()).unwrap();
    *AFTER_READING.lock().unwrap() = Some(moved_once_a_is_read);
    // One thread, and fewer files than the pool takes: read in order on
    // this thread, `p/a.go` first.
    let read = Engine::new(1).unwrap().go_read(
        Path::new("."),
        &["p/a.go".to_owned(), "p/b.go".to_owned()],
        None,
        None,
        Groups::default(),
    );
    *AFTER_READING.lock().unwrap() = None;

    let index = folded(&read, Path::new("."), &there, None);

    std::env::set_current_dir(started_in).unwrap();
    assert_eq!(read.root, Some(read_in));
    let read_names: Vec<&str> = ["p/a.go", "p/b.go"]
        .iter()
        .flat_map(|path| read.definitions(path).unwrap())
        .map(|definition| definition.name.as_str())
        .collect();
    assert_eq!(read_names, ["Here", "HereToo"]);
    assert_eq!(
        definitions(&index),
        [
            ("proj.p.a.There".to_owned(), Label::Function),
            ("proj.p.b.ThereToo".to_owned(), Label::Function),
        ]
    );
}
