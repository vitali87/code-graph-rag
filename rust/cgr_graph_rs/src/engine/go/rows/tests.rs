//! The relationship rows on what contains a Go file's Module and each of
//! its definitions, as pass 2 and stage 6 write them for the same sources:
//! the structure map's Package, a Folder or the Project above a module, the
//! module above a definition at a file's level, an interface above its
//! method specs, a receiver's type above its method, whatever language
//! holds that name, and the function or method a type or a function is
//! declared in. `codebase_rag/tests/test_go_engine_definition_rows.py`
//! compares them with Python's on every Go snippet the tests write.

use std::collections::BTreeSet;
use std::fs;

use super::super::imports::ModulePath;
use super::super::index::Location;
use super::super::GO_LANGUAGE;
use super::*;
use crate::engine::ignore::IgnoreRules;
use crate::engine::merge::{NamingInputs, NamingRules, ProjectIndex};
use crate::engine::tests::Scratch;
use crate::engine::Engine;
use crate::trees::tests::rules;

const PROJECT: &str = "proj";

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
/// `threads` threads with their rows read, for the files of `only` alone
/// when it is given.
fn indexed(
    scratch: &Scratch,
    threads: usize,
    files: &[(&str, &str)],
    only: Option<&BTreeSet<String>>,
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
    let module_paths: [ModulePath; 0] = [];
    let rules = rules();
    Engine::new(threads)
        .unwrap()
        .go_index_rows(
            claims,
            &inputs,
            &module_paths,
            Vec::new(),
            Some(&rules),
            only,
        )
        .unwrap()
}

/// A row as `(start label, start value, rel_type, end label, end value)`.
type Spelled = (String, String, &'static str, String, String);

fn spelled(row: &Relationship) -> Spelled {
    (
        row.start.label.clone(),
        row.start.value.to_string_lossy().into_owned(),
        row.rel_type,
        row.end.label.clone(),
        row.end.value.to_string_lossy().into_owned(),
    )
}

fn row(start: (&str, &str), rel_type: &'static str, end: (&str, &str)) -> Spelled {
    (
        start.0.to_owned(),
        start.1.to_owned(),
        rel_type,
        end.0.to_owned(),
        end.1.to_owned(),
    )
}

/// Each of `paths`' rows, spelled, the structure map `elements` and what
/// other languages hold, `others`, handed in.
fn rows_of(
    index: &ProjectIndex,
    scratch: &Scratch,
    elements: &[(String, Option<String>)],
    others: &[(String, String)],
    paths: &[&str],
) -> Vec<Vec<Spelled>> {
    let inputs = RowInputs {
        root: &scratch.0,
        project_name: PROJECT,
        elements,
        others,
        case: None,
    };
    let paths: Vec<String> = paths.iter().map(|path| (*path).to_owned()).collect();
    relationships(index, &inputs, &paths)
        .iter()
        .map(|rows| rows.iter().map(spelled).collect())
        .collect()
}

fn elements(pairs: &[(&str, Option<&str>)]) -> Vec<(String, Option<String>)> {
    pairs
        .iter()
        .map(|(key, qn)| ((*key).to_owned(), qn.map(str::to_owned)))
        .collect()
}

#[test]
fn a_module_hangs_off_its_package_its_folder_or_the_project() {
    let scratch = Scratch::new("go-rows-modules");
    let files = [
        ("main.go", "package main\n"),
        ("a/a.go", "package a\n"),
        ("b/c/c.go", "package c\n"),
    ];
    let index = indexed(&scratch, 1, &files, None);
    let plain = elements(&[
        (".", None),
        ("a", Some("proj.a")),
        ("b", None),
        ("b/c", None),
    ]);
    let folder = posix(&resolve(&scratch.0.join("b/c")))
        .to_string_lossy()
        .into_owned();

    assert_eq!(
        rows_of(
            &index,
            &scratch,
            &plain,
            &[],
            &["main.go", "a/a.go", "b/c/c.go"]
        ),
        [
            vec![row(
                ("Project", PROJECT),
                CONTAINS_MODULE,
                ("Module", "proj.main")
            )],
            vec![row(
                ("Package", "proj.a"),
                CONTAINS_MODULE,
                ("Module", "proj.a.a")
            )],
            vec![row(
                ("Folder", &folder),
                CONTAINS_MODULE,
                ("Module", "proj.b.c.c")
            )],
        ]
    );
    // A root that is a package holds its files' modules, as the structure
    // map names it for `.`.
    let packaged = elements(&[(".", Some(PROJECT))]);
    assert_eq!(
        rows_of(&index, &scratch, &packaged, &[], &["main.go"]),
        [vec![row(
            ("Package", PROJECT),
            CONTAINS_MODULE,
            ("Module", "proj.main")
        )]]
    );
}

const PACKAGE_A: [(&str, &str); 2] = [
    (
        "a/a.go",
        "package a\n\ntype T struct{}\n\ntype I interface{ M() }\n\n\
         func F() {\n\ttype Local struct{}\n\t_ = Local{}\n}\n\n\
         func (t *T) Get() int {\n\ttype Inner int\n\treturn 0\n}\n\n\
         func (m Missing) Orphan() {}\n",
    ),
    ("a/b.go", "package a\n\nfunc (t T) Other() {}\n"),
];

#[test]
fn each_definition_hangs_off_what_pass_2_and_stage_6_hang_it_off() {
    let scratch = Scratch::new("go-rows-definitions");
    let index = indexed(&scratch, 1, &PACKAGE_A, None);
    let map = elements(&[(".", None), ("a", Some("proj.a"))]);
    let module = ("Module", "proj.a.a");

    assert_eq!(
        rows_of(&index, &scratch, &map, &[], &["a/a.go", "a/b.go"]),
        [
            vec![
                row(("Package", "proj.a"), CONTAINS_MODULE, module),
                row(module, DEFINES, ("Function", "proj.a.a.F")),
                row(module, DEFINES, ("Class", "proj.a.a.T")),
                row(module, DEFINES, ("Interface", "proj.a.a.I")),
                row(
                    ("Interface", "proj.a.a.I"),
                    DEFINES_METHOD,
                    ("Method", "proj.a.a.I.M")
                ),
                row(
                    ("Function", "proj.a.a.F"),
                    DEFINES,
                    ("Class", "proj.a.a.Local")
                ),
                // The receiver method's own name, which only stage 6 gives
                // it, read back by where it starts.
                row(
                    ("Method", "proj.a.a.T.Get"),
                    DEFINES,
                    ("Type", "proj.a.a.Inner")
                ),
                row(
                    ("Class", "proj.a.a.T"),
                    DEFINES_METHOD,
                    ("Method", "proj.a.a.T.Get")
                ),
                // No type of that name: the method anchors to its module.
                row(module, DEFINES, ("Method", "proj.a.a.Missing.Orphan")),
            ],
            vec![
                row(
                    ("Package", "proj.a"),
                    CONTAINS_MODULE,
                    ("Module", "proj.a.b")
                ),
                row(
                    ("Class", "proj.a.a.T"),
                    DEFINES_METHOD,
                    ("Method", "proj.a.a.T.Other")
                ),
            ],
        ]
    );
}

#[test]
fn a_name_another_language_holds_is_a_parent_under_its_label() {
    // Python's one registry holds every language, so a receiver whose type
    // no Go file declares hangs off what holds that name, such as a C#
    // enum under the Go module's name.
    let scratch = Scratch::new("go-rows-others");
    let index = indexed(&scratch, 1, &PACKAGE_A, None);
    let others = [("proj.a.a.Missing".to_owned(), "Enum".to_owned())];

    let found = rows_of(&index, &scratch, &[], &others, &["a/a.go"]);

    assert_eq!(
        found[0].last(),
        Some(&row(
            ("Enum", "proj.a.a.Missing"),
            DEFINES_METHOD,
            ("Method", "proj.a.a.Missing.Orphan")
        ))
    );
}

#[test]
fn a_declaration_is_found_by_the_name_python_rebuilds_for_it() {
    // A function is named again from its node, so a type in the second of
    // two functions `F` hangs off the first, as Python's deferred link
    // finds it; a receiver method is read back by its start, so a type in
    // the second build's copy of `T.M` hangs off that copy.
    let scratch = Scratch::new("go-rows-identity");
    let files = [
        (
            "d/d.go",
            "package d\n\ntype T struct{}\n\nfunc F() {}\n\nfunc F() {\n\ttype L struct{}\n}\n",
        ),
        (
            "d/m_linux.go",
            "package d\n\nfunc (t T) M() {\n\ttype X int\n}\n",
        ),
        (
            "d/m_windows.go",
            "package d\n\nfunc (t T) M() {\n\ttype Y int\n}\n",
        ),
    ];
    let index = indexed(&scratch, 1, &files, None);

    let found = rows_of(&index, &scratch, &[], &[], &["d/d.go", "d/m_windows.go"]);

    assert!(found[0].contains(&row(
        ("Function", "proj.d.d.F"),
        DEFINES,
        ("Class", "proj.d.d.L")
    )));
    assert!(found[1].contains(&row(
        ("Method", "proj.d.d.T.M@3"),
        DEFINES,
        ("Type", "proj.d.m_windows.Y")
    )));
}

#[test]
fn an_anonymous_parent_is_the_definition_its_name_says_starts_there() {
    // `_claimed_qn_for_anonymous_guess`: a parent asked for by an
    // `anonymous_<row>_<column>` name no registration holds is the
    // registered definition at that row and column, if any.
    let mut index = ProjectIndex::default();
    index.registry.register(
        "proj.m.claimed".to_owned(),
        "claimed".to_owned(),
        Label::Function,
        (4, 0),
        None,
    );
    index.go.locations.insert(
        ("proj.m".to_owned(), 4, 0),
        Location {
            label: Label::Function,
            qualified_name: "proj.m.claimed".to_owned(),
            container: None,
        },
    );
    index.go.locations.insert(
        ("proj.m".to_owned(), 9, 1),
        Location {
            label: Label::Function,
            qualified_name: "proj.m.gone".to_owned(),
            container: None,
        },
    );
    let child = |name: &str, parent: &str| Child {
        label: Label::Class,
        qualified_name: format!("proj.m.{name}"),
        parent: Parent::Enclosing(Enclosing::Declaration {
            scope: Vec::new(),
            name: parent.to_owned(),
        }),
    };
    index.go.containment.insert(
        "m.go".to_owned(),
        Contained {
            module_qn: "proj.m".to_owned(),
            children: vec![
                child("A", "anonymous_3_0"),
                // Registered nowhere, so the module.
                child("B", "anonymous_8_1"),
                // Not a position.
                child("C", "anonymous_3"),
                child("D", "anonymous_x_0"),
            ],
            ..Contained::default()
        },
    );
    let scratch = Scratch::new("go-rows-claimed");

    let found = rows_of(&index, &scratch, &[], &[], &["m.go"]);

    let module = ("Module", "proj.m");
    assert_eq!(
        found[0][1..],
        [
            row(
                ("Function", "proj.m.claimed"),
                DEFINES,
                ("Class", "proj.m.A")
            ),
            row(module, DEFINES, ("Class", "proj.m.B")),
            row(module, DEFINES, ("Class", "proj.m.C")),
            row(module, DEFINES, ("Class", "proj.m.D")),
        ]
    );
}

#[test]
fn rows_are_read_for_the_files_asked_for_alone_and_change_nothing_else() {
    let scratch = Scratch::new("go-rows-only");
    let only: BTreeSet<String> = ["a/b.go".to_owned()].into();
    let all = indexed(&scratch, 1, &PACKAGE_A, None);
    let mut some = indexed(&scratch, 1, &PACKAGE_A, Some(&only));

    assert_eq!(some.go.containment.keys().collect::<Vec<_>>(), ["a/b.go"]);
    assert_eq!(some.go.containment["a/b.go"], all.go.containment["a/b.go"]);
    assert_eq!(
        some.go.definition_rows.keys().collect::<Vec<_>>(),
        ["a/b.go"]
    );
    // Every file read carries the md5 of its bytes, read for rows or not.
    assert_eq!(some.go.read_digests, all.go.read_digests);
    let mut rest = all.clone();
    for held in [&mut some, &mut rest] {
        held.go.definition_rows.clear();
        held.go.containment.clear();
        held.go.read_digests.clear();
    }
    assert_eq!(some, rest);
}

#[test]
fn the_rows_are_the_same_on_any_number_of_threads() {
    let scratch = Scratch::new("go-rows-threads");
    let paths = ["a/a.go", "a/b.go"];
    let one = indexed(&scratch, 1, &PACKAGE_A, None);
    let expected = rows_of(&one, &scratch, &[], &[], &paths);

    for threads in [2, 4, 0] {
        let many = indexed(&scratch, threads, &PACKAGE_A, None);
        assert_eq!(many.go.containment, one.go.containment);
        assert_eq!(rows_of(&many, &scratch, &[], &[], &paths), expected);
    }
}

#[test]
fn a_file_the_index_did_not_read_has_no_rows() {
    let scratch = Scratch::new("go-rows-unread");
    let index = indexed(&scratch, 1, &PACKAGE_A, None);

    assert_eq!(
        rows_of(&index, &scratch, &[], &[], &["a/missing.go"]),
        [Vec::<Spelled>::new()]
    );
}

#[test]
fn the_names_are_each_listed_once() {
    let names: BTreeSet<&str> = NAMES.iter().map(|(name, _)| *name).collect();

    assert_eq!(names.len(), NAMES.len());
}

#[test]
fn each_file_read_for_its_rows_carries_the_md5_of_the_bytes_read() {
    // The run compares it with the bytes it commits to its hash cache: a
    // file edited in between is read again by the next run. A file read for
    // the index alone carries it too, as its bytes place what other files
    // resolve against.
    let scratch = Scratch::new("go-rows-digests");
    let files = [
        ("a/a.go", "package a\n\nfunc A() {}\n"),
        ("b/b.go", "package b\n"),
    ];
    let only: BTreeSet<String> = ["a/a.go".to_owned()].into();
    let index = indexed(&scratch, 2, &files, Some(&only));

    let md5 = |rel: &str| crate::engine::md5_file(&scratch.0.join(rel)).unwrap();
    assert_eq!(
        index.go.read_digests,
        [
            ("a/a.go".to_owned(), md5("a/a.go")),
            ("b/b.go".to_owned(), md5("b/b.go"))
        ]
        .into()
    );
    assert_eq!(
        indexed(&Scratch::new("go-rows-digests-all"), 1, &files, None)
            .go
            .read_digests
            .len(),
        2
    );
}
