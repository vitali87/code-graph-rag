//! What contains the definitions of small projects.
//! `codebase_rag/tests/test_python_engine_rows.py` holds the rows to the ones
//! Python writes on generated projects.

use std::ffi::OsString;
use std::path::Path;

use super::super::fold::tests::{folded, foreign, python, File};
use super::super::fold::Foreign;
use super::*;

/// What contains each Module and definition of `files`: `/` between the two
/// for a Module, `<` for a method and its class, else `:`.
fn contained(test: &str, files: &[File<'_>], held: Vec<Foreign>) -> Vec<String> {
    let fold = folded(test, files, held);
    let elements = [("pkg".to_owned(), Some("p.pkg".to_owned()))];
    let inputs = RowInputs {
        root: Path::new("/nowhere"),
        project_name: "p",
        elements: &elements,
        held: &fold.foreign,
        case: None,
    };
    let shown = |value: &OsString| value.to_str().unwrap().to_owned();
    relationships(&fold.index.registry, &fold.files, &inputs)
        .iter()
        .flatten()
        .map(|row| {
            let by = match row.rel_type {
                DEFINES_METHOD => "<",
                CONTAINS_MODULE => "/",
                _ => ":",
            };
            let (start, end) = (&row.start, &row.end);
            let (parent, child) = (shown(&start.value), shown(&end.value));
            format!("{} {parent} {by} {} {child}", start.label, end.label)
        })
        .collect()
}

fn in_one(test: &str, text: &str) -> Vec<String> {
    let found = contained(test, &[python("a.py", text)], Vec::new());
    assert_eq!(found[0], "Project p / Module p.a");
    found[1..].to_vec()
}

#[test]
fn a_module_is_its_package_s_its_folder_s_or_the_project_s() {
    let files = [
        python("pkg/__init__.py", ""),
        python("pkg/deep/m.py", ""),
        python("top.py", ""),
    ];

    assert_eq!(
        contained("modules", &files, Vec::new()),
        [
            "Package p.pkg / Module p.pkg",
            "Folder /nowhere/pkg/deep / Module p.pkg.deep.m",
            "Project p / Module p.top",
        ]
    );
}

#[test]
fn a_function_contains_what_is_written_in_it_through_any_class() {
    let text = "def f():\n\
                \x20class C:\n\
                \x20 def m(self):\n\
                \x20  def g(): pass\n\
                \x20  class D: pass\n\
                \x20 class E: pass\n\
                class F:\n\
                \x20class G:\n\
                \x20 def n(self): pass\n";

    assert_eq!(
        in_one("nested", text),
        [
            "Module p.a : Function p.a.f",
            "Method p.a.f.C.m : Function p.a.f.C.m.g",
            "Function p.a.f : Class p.a.f.C",
            "Class p.a.f.C < Method p.a.f.C.m",
            "Method p.a.f.C.m : Class p.a.f.C.m.D",
            "Function p.a.f : Class p.a.f.C.E",
            "Module p.a : Class p.a.F",
            "Module p.a : Class p.a.F.G",
            "Class p.a.F.G < Method p.a.F.G.n",
        ]
    );
}

#[test]
fn a_parent_is_found_by_the_name_it_asked_for() {
    // The second `f` is `f@3`, and the class has the plain `h`.
    let text = "def f():\n\
                \x20def a(): pass\n\
                def f():\n\
                \x20def b(): pass\n\
                class h: pass\n\
                def h():\n\
                \x20def c(): pass\n";

    assert_eq!(
        in_one("asked", text),
        [
            "Module p.a : Function p.a.f",
            "Function p.a.f : Function p.a.f.a",
            "Module p.a : Function p.a.f@3",
            "Function p.a.f : Function p.a.f.b",
            "Module p.a : Function p.a.h@6",
            "Class p.a.h : Function p.a.h.c",
            "Module p.a : Class p.a.h",
        ]
    );
}

#[test]
fn a_function_with_no_node_leaves_its_own_to_a_namesake() {
    let text = "from typing import overload\n\
                @overload\n\
                def f(x: int):\n\
                \x20def a(): pass\n\
                class C:\n\
                \x20@overload\n\
                \x20def f(self, x: int):\n\
                \x20 def b(): pass\n\
                \x20def f(self, x): pass\n\
                def f(x): pass\n";

    assert_eq!(
        in_one("stub", text),
        [
            "Function p.a.f : Function p.a.f.a",
            "Method p.a.C.f : Function p.a.C.f.b",
            "Module p.a : Function p.a.f",
            "Module p.a : Class p.a.C",
            "Class p.a.C < Method p.a.C.f",
        ]
    );
}

#[test]
fn a_name_another_language_holds_is_a_parent_too() {
    let text = "class C:\n\x20def m(self):\n\x20 def f(): pass\n";
    let held = vec![foreign("p.a.C.m", "Interface")];

    assert_eq!(
        contained("foreign", &[python("a.py", text)], held)[1..],
        [
            "Interface p.a.C.m : Function p.a.C.m.f",
            "Module p.a : Class p.a.C",
            "Class p.a.C < Method p.a.C.m@2",
        ]
    );
}

#[test]
fn a_place_a_name_spells_is_read_as_python_reads_it() {
    assert_eq!(spelled("p.a.anonymous_3_14"), Some((4, 14)));
    for other in [
        "p.a.anonymous_3",
        "p.a.anonymous_3_",
        "p.a.anonymous_3_1_4",
        "p.a.anonymous_x_1",
        "p.anonymous_3_1.f",
        "anonymous_99999999999999999999999_1",
    ] {
        assert_eq!(spelled(other), None, "{other}");
    }
}
