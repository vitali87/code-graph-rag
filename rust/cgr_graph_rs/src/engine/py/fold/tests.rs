//! The fold on small projects: names across files, names kept for a class,
//! names held by what is not read here, files that cannot be read, and the
//! same index on any number of threads.
//! `codebase_rag/tests/test_python_engine_fold.py` holds the fold to
//! Python's registry on generated repositories.

use std::fs;
use std::path::Path;
use std::sync::Arc;

use super::*;
use crate::engine::ignore::IgnoreRules;
use crate::engine::js_ts::facts::Groups;
use crate::engine::js_ts::resolve::files::Files;
use crate::engine::merge::NamingRules;
use crate::engine::py::resolve::Layout;
use crate::engine::py::tests::Stub;
use crate::engine::read::HeldBytes;
use crate::engine::tests::Scratch;
use crate::trees::tests::rules;

const C_SHARP: &str = "csharp";
/// Two classes of the standard library and another path of one.
const LIBRARY: &str = "class\tcmd.Cmd\t\tcmdloop precmd\n\
    class\tpdb.Pdb\tcmd.Cmd\tset_trace\n\
    alias\tdebug.Pdb\tpdb.Pdb\n";

fn strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|item| (*item).to_owned()).collect()
}

fn naming() -> NamingRules {
    let languages = [(".py", PYTHON_LANGUAGE), (".cs", C_SHARP)];
    NamingRules::new(
        languages
            .iter()
            .map(|(ext, language)| ((*ext).to_owned(), (*language).to_owned()))
            .collect(),
        &[],
        Vec::new(),
        ".d.",
        strings(&["__init__.py"]),
        ".ipynb".to_owned(),
    )
}

fn no_rules() -> IgnoreRules {
    IgnoreRules::new(Vec::<&str>::new(), Vec::<&str>::new())
}

/// A file of a project: its path, its language and its text, or none for a
/// file that is not there.
pub type File<'f> = (&'f str, &'f str, Option<&'f str>);

/// A name another language's definition holds, under `label`.
pub fn foreign(name: &str, label: &str) -> Foreign {
    Foreign {
        held: Held {
            qualified_name: name.to_owned(),
            natural: name.to_owned(),
            line: 0,
            column: 0,
            origin: None,
        },
        label: label.to_owned(),
        is_type: label == Label::Class.name(),
    }
}

pub fn python<'f>(path: &'f str, text: &'f str) -> File<'f> {
    (path, PYTHON_LANGUAGE, Some(text))
}

/// `text` written at each path of `files` under `root`, but for a file that is
/// not there.
fn written(root: &Path, files: &[File<'_>]) {
    for (path, _, text) in files {
        let path = root.join(path);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        text.iter().for_each(|text| fs::write(&path, text).unwrap());
    }
}

fn claims_of(files: &[File<'_>]) -> Vec<(usize, String, String)> {
    files
        .iter()
        .enumerate()
        .map(|(place, (path, language, _))| (place, (*path).to_owned(), (*language).to_owned()))
        .collect()
}

/// `run` given how the modules under `root` are named and how its files are
/// read, those of `sources` from there.
fn reading<R>(
    root: &Path,
    sources: &Sources,
    run: impl FnOnce(&NamingInputs<'_>, &Reads<'_>) -> R,
) -> R {
    let (ignored, tables, trees) = (no_rules(), naming(), rules());
    let naming = NamingInputs {
        root,
        project_name: "p",
        rules: &ignored,
        naming: &tables,
        dot_suffix: false,
    };
    let rules = WalkRules {
        trees: &trees,
        interface: None,
        library: Library::read(LIBRARY),
        no_local_methods: false,
        groups: Groups::default(),
    };
    let project = Project {
        name: "p",
        layout: &Layout::default(),
        files: &Files::new(root),
    };
    let reads = Reads {
        project: &project,
        sources,
        rules: &rules,
        interpreter: &Stub,
    };
    run(&naming, &reads)
}

/// The fold of `files`, in their order, around the names `held`.
fn folded_by(name: &str, files: &[File<'_>], held: Vec<Foreign>, engine: &Engine) -> PythonIndex {
    let scratch = Scratch::new(&format!("py-fold-{name}"));
    written(&scratch.0, files);
    reading(&scratch.0, &Sources::new(), |naming, reads| {
        engine
            .python_index(
                &claims_of(files),
                naming,
                held,
                reads.project,
                reads.rules,
                reads.interpreter,
            )
            .unwrap()
    })
}

pub fn folded(name: &str, files: &[File<'_>], held: Vec<Foreign>) -> PythonIndex {
    folded_by(name, files, held, &Engine::new(1).unwrap())
}

/// Each file's path, its module and the names of its definitions.
fn names(index: &PythonIndex) -> Vec<(&str, Vec<&str>)> {
    index
        .files
        .iter()
        .map(|file| {
            let rows = file.rows.iter().map(|row| row.qualified_name.as_str());
            (file.path.as_str(), rows.collect())
        })
        .collect()
}

#[test]
fn files_of_one_stem_are_told_apart_and_registered_in_walk_order() {
    let index = folded(
        "stem",
        &[
            python("a/b.py", "def f(): pass\nclass f: pass\n"),
            python(
                "a/__init__.py",
                "class b:\n def f(self): pass\ndef c(): pass\n",
            ),
            python("a/b/__init__.py", "def f(): pass\n"),
        ],
        Vec::new(),
    );

    assert_eq!(
        names(&index),
        [
            // `f` is kept for the class.
            ("a/b.py", vec!["p.a.b", "p.a.b.f", "p.a.b.f@2"]),
            (
                "a/__init__.py",
                vec!["p.a", "p.a.c", "p.a.b", "p.a.b.f@2_1"]
            ),
            ("a/b/__init__.py", vec!["p.a.b.py", "p.a.b.py.f"]),
        ]
    );
    let registered: Vec<&str> = index
        .index
        .registry
        .registered()
        .iter()
        .map(|entry| entry.qualified_name.as_str())
        .collect();
    let rows: Vec<&str> = names(&index)
        .into_iter()
        .flat_map(|(_, rows)| rows.into_iter().skip(1))
        .collect();
    assert_eq!(registered, rows);
}

#[test]
fn a_held_name_sends_a_definition_to_its_line() {
    let index = folded(
        "held",
        &[python(
            "a.py",
            "class C:\n def m(self): pass\n def n(self): pass\n",
        )],
        ["p.a.C", "p.a.C@1.n", "p.a.other"]
            .map(|name| foreign(name, "Function"))
            .into(),
    );

    assert_eq!(
        names(&index),
        [("a.py", vec!["p.a", "p.a.C@1", "p.a.C@1.m", "p.a.C@1.n@3"])]
    );
}

#[test]
fn a_file_that_cannot_be_read_leaves_its_module_s_name_to_the_next() {
    // The stand-in interpreter decodes `asked.py` alone.
    let asks = "# coding: shift_jis\ndef lost(): pass\n";
    let index = folded(
        "unreadable",
        &[
            ("a.py", PYTHON_LANGUAGE, None),
            python("b.py", asks),
            python("asked.py", asks),
            python("a/__init__.py", "def f(): pass\n"),
            python("b/__init__.py", "from . import c\ndef f(): pass\n"),
        ],
        Vec::new(),
    );

    assert_eq!(
        names(&index),
        [
            ("asked.py", vec!["p.asked", "p.asked.told"]),
            ("a/__init__.py", vec!["p.a", "p.a.f"]),
            ("b/__init__.py", vec!["p.b", "p.b.f"]),
        ]
    );
    assert_eq!(index.unreadable, ["a.py", "b.py"]);
    // What its imports mean is asked under the name it has in the end.
    let bound = &index.files[2].bindings;
    let alone = folded(
        "readable",
        &[python("b/__init__.py", "from . import c\ndef f(): pass\n")],
        Vec::new(),
    );
    assert_eq!(bound, &alone.files[0].bindings);
}

/// The fold of `after`'s claims from what was read ahead of it by `ahead`'s:
/// `sources` from there and the rest of `before` from the disk, which holds
/// `after` by the time of the fold.
fn read_ahead(
    name: &str,
    (before, sources): (&[File<'_>], &[(&str, &str)]),
    after: &[File<'_>],
) -> PythonIndex {
    let scratch = Scratch::new(&format!("py-ahead-{name}"));
    let root = &scratch.0;
    let sources: Sources = sources
        .iter()
        .map(|(path, text)| {
            let held: HeldBytes = Arc::new(text.as_bytes().to_vec());
            ((*path).to_owned(), held)
        })
        .collect();
    let engine = Engine::new(1).unwrap();
    written(root, before);
    reading(root, &sources, |naming, reads| {
        let ahead = engine
            .python_prepare(&claims_of(before), naming, reads, None)
            .unwrap();
        before
            .iter()
            .filter(|(_, _, text)| text.is_some())
            .for_each(|(path, _, _)| fs::remove_file(root.join(path)).unwrap());
        written(root, after);
        let prepared = engine
            .python_prepare(&claims_of(after), naming, reads, Some(ahead))
            .unwrap();
        engine.python_fold(prepared, naming, Vec::new(), &reads.rules.library)
    })
}

#[test]
fn what_was_read_ahead_is_folded_without_another_read() {
    let index = read_ahead(
        "once",
        (
            &[
                python("a.py", "def on_disk(): pass\n"),
                python("b.py", "def first(): pass\n"),
                python("gone.py", "def f(): pass\n"),
            ],
            &[("a.py", "def the_run_s(): pass\n")],
        ),
        &[
            python("a.py", "def later(): pass\n"),
            python("b.py", "def later(): pass\n"),
        ],
    );

    assert_eq!(
        names(&index),
        [
            ("a.py", vec!["p.a", "p.a.the_run_s"]),
            ("b.py", vec!["p.b", "p.b.first"]),
        ]
    );
}

#[test]
fn a_name_an_invalid_byte_cuts_short_is_told() {
    let scratch = Scratch::new("py-cut-names");
    let text = b"def calc\xffulate(): pass\nclass Whole:\n  def me\xffthod(self): pass\n";
    let held: HeldBytes = Arc::new(text.to_vec());
    let sources = Sources::from([("a.py".to_owned(), held)]);
    let claims = claims_of(&[python("a.py", "")]);

    let prepared = reading(&scratch.0, &sources, |naming, reads| {
        let engine = Engine::new(1).unwrap();
        engine.python_prepare(&claims, naming, reads, None).unwrap()
    });

    // The grammar takes up again after the byte.
    assert_eq!(prepared.files[0].extracted.cut_names, ["ulate", "thod"]);
}

#[test]
fn a_file_not_read_ahead_is_not_read_by_the_fold() {
    // Pass 2 met nothing of it, so nothing waits for its rows.
    let index = read_ahead(
        "unread",
        (
            &[
                ("a.py", PYTHON_LANGUAGE, None),
                python("a/__init__.py", "def f(): pass\n"),
            ],
            &[],
        ),
        &[
            python("a.py", "def late(): pass\n"),
            python("a/__init__.py", "def f(): pass\n"),
        ],
    );

    assert_eq!(names(&index), [("a/__init__.py", vec!["p.a", "p.a.f"])]);
    assert_eq!(index.unreadable, ["a.py"]);
}

#[test]
fn a_module_the_claims_name_otherwise_by_the_fold_is_read_again() {
    let both = [
        python("a.py", "def f(): pass\n"),
        python("a/__init__.py", "from . import c\ndef g(): pass\n"),
    ];
    let index = read_ahead("renamed", (&both, &[]), &both[1..]);

    assert_eq!(names(&index), [("a/__init__.py", vec!["p.a", "p.a.g"])]);
    let alone = folded("alone", &both[1..], Vec::new());
    assert_eq!(index.files[0].bindings, alone.files[0].bindings);
}

#[test]
fn a_file_of_another_language_claims_a_module_and_a_notebook_is_read_as_one() {
    let notebook = r#"{"cells": [
        {"cell_type": "code", "source": "%time\ndef g(): pass"}
    ], "nbformat": 4}"#;
    let index = folded(
        "others",
        &[
            ("a.cs", C_SHARP, Some("class A {}")),
            python("a.py", "def f(): pass\n"),
            python("n.ipynb", notebook),
            python("refused.ipynb", "{}"),
            python("n/ipynb.py", "def f(): pass\n"),
        ],
        Vec::new(),
    );

    let modules: Vec<(&str, &str)> = index
        .index
        .modules
        .iter()
        .map(|(module_qn, module)| (module_qn.as_str(), module.path.as_str()))
        .collect();
    assert_eq!(
        modules,
        [
            ("p.a.cs", "a.cs"),
            ("p.a.py", "a.py"),
            ("p.n.ipynb", "n.ipynb"),
            ("p.n.ipynb.py", "n/ipynb.py"),
        ]
    );
    assert_eq!(
        names(&index),
        [
            ("a.py", vec!["p.a.py", "p.a.py.f"]),
            ("n.ipynb", vec!["p.n.ipynb", "p.n.ipynb.g"]),
            ("n/ipynb.py", vec!["p.n.ipynb.py", "p.n.ipynb.py.f"]),
        ]
    );
    assert_eq!(index.unreadable, ["refused.ipynb"]);
}

#[test]
fn the_fold_is_the_same_on_any_number_of_threads() {
    let stems = ["b", "__init__", "b/__init__", "b/f"];
    let paths: Vec<String> = (0..10)
        .flat_map(|n| stems.map(|stem| format!("a{n}/{stem}.py")))
        .collect();
    let text = "class b:\n def f(self): pass\n def f(self): pass\ndef f(): pass\n";
    let files: Vec<File<'_>> = paths.iter().map(|path| python(path, text)).collect();
    let on = |threads: usize| {
        let engine = Engine::always_pooled(threads).unwrap();
        folded_by(&format!("threads-{threads}"), &files, Vec::new(), &engine)
    };
    let one = on(1);

    for threads in [2, 4] {
        let found = on(threads);
        assert_eq!(found.files, one.files);
        assert_eq!(
            found.index.registry.registered(),
            one.index.registry.registered()
        );
    }
}
