//! What a written module name means, on folders of its own for each rule.
//! `test_python_engine_import_tables.py` holds the same rules against the
//! Python this is a port of.

use std::fs;

use super::*;
use crate::engine::tests::Scratch;

fn project_files(name: &str, files: &[&str]) -> (Scratch, Files) {
    let scratch = Scratch::new(&format!("py-resolve-{name}"));
    for file in files {
        let path = scratch.0.join(file);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, "").unwrap();
    }
    let files = Files::new(&scratch.0);
    (scratch, files)
}

fn roots(rows: &[(&str, &[(&str, &str)])]) -> Layout {
    let owned = |(prefix, folder): &(&str, &str)| ((*prefix).to_owned(), (*folder).to_owned());
    Layout {
        roots: rows
            .iter()
            .map(|(head, rows)| ((*head).to_owned(), rows.iter().map(owned).collect()))
            .collect(),
        ..Layout::default()
    }
}

/// What each of `names` means in a project called `demo`.
fn absolute(files: &Files, layout: &Layout, names: &[&str]) -> Vec<String> {
    let project = Project {
        name: "demo",
        layout,
        files,
    };
    names.iter().map(|name| project.absolute(name)).collect()
}

#[test]
fn what_the_root_holds_is_the_project_s() {
    let (_scratch, files) = project_files("root", &["acme/work.py", "top.py", "stub.pyi", "c.so"]);
    let names = [
        "acme.gone",
        "acme",
        "top.x",
        "stub",
        "c",
        "os.path",
        "acm",
        "",
    ];
    assert_eq!(
        absolute(&files, &Layout::default(), &names),
        // The root itself is a folder too, so an empty name is the project's.
        [
            "demo.acme.gone",
            "demo.acme",
            "demo.top.x",
            "demo.stub",
            "c",
            "os.path",
            "acm",
            "demo."
        ]
    );
}

#[test]
fn a_source_root_answers_for_the_names_it_is_known_for() {
    let held = ["src/acme/work.py", "libs/b/two/part.py", "lib/w/button.py"];
    let (_scratch, files) = project_files("source", &held);
    let layout = roots(&[
        ("acme", &[("acme", "src.acme")]),
        ("two", &[("two", "libs.a.two"), ("two", "libs.b.two")]),
        ("wide", &[("wide.w", "lib.w")]),
        ("deep", &[("deep", "lib"), ("deep.w", "lib.w")]),
    ]);
    let names = [
        // A sole root is taken at its word, whether or not it holds the name.
        "acme.work",
        "acme.gone",
        "acme",
        // Of two, the one that holds it, and neither when none does.
        "two.part",
        "two.none",
        // A root known for part of a name says nothing of the rest of it.
        "wide.w.button",
        "wide.other",
        "wide.wide",
        // The longer prefix is asked first.
        "deep.w.button",
    ];
    assert_eq!(
        absolute(&files, &layout, &names),
        [
            "demo.src.acme.work",
            "demo.src.acme.gone",
            "demo.src.acme",
            "demo.libs.b.two.part",
            "two.none",
            "demo.lib.w.button",
            "wide.other",
            "wide.wide",
            "demo.lib.w.button",
        ]
    );
}

#[test]
fn the_project_s_own_name_is_its_package_or_its_folder() {
    let held = ["demo/core.py", "python/demo/core.py", "tools.py"];
    let (_scratch, files) = project_files("named", &held);
    let names = ["demo.core", "demo", "demo.tools", "demonstration"];

    let plain = Layout::default();
    assert_eq!(absolute(&files, &plain, &names), names);

    let named = Layout {
        named: true,
        ..Layout::default()
    };
    assert_eq!(
        absolute(&files, &named, &names),
        [
            "demo.demo.core",
            "demo.demo",
            "demo.demo.tools",
            "demonstration"
        ]
    );

    // A name only the clone's folder has keeps that one.
    let below = roots(&[("demo", &[("demo", "python.demo")])]);
    assert_eq!(
        absolute(&files, &below, &names),
        [
            "demo.python.demo.core",
            "demo.python.demo",
            "demo.tools",
            "demonstration"
        ]
    );
}

#[test]
fn a_root_that_is_a_package_imports_under_its_name_alone() {
    let (_scratch, files) = project_files("package", &["__init__.py", "core.py", "sub/a.py"]);
    let layout = Layout {
        package: true,
        ..roots(&[("demo", &[("demo", "python.demo")])])
    };
    assert_eq!(
        absolute(&files, &layout, &["demo.core", "core", "sub.a"]),
        ["demo.core", "core", "sub.a"]
    );
}

#[test]
fn dots_climb_from_the_module_s_folder() {
    let held = [
        "pkg/sub/mod.py",
        "pkg/sub/__init__.py",
        "stubs/__init__.pyi",
    ];
    let (_scratch, files) = project_files("dots", &held);
    let layout = Layout::default();
    let project = Project {
        name: "demo",
        layout: &layout,
        files: &files,
    };
    let expected = [
        ("demo.pkg.sub.mod", 1, "", "demo.pkg.sub"),
        ("demo.pkg.sub.mod", 2, "a.b", "demo.pkg.a.b"),
        // To the root and past it: the project.
        ("demo.pkg.sub.mod", 3, "", "demo"),
        ("demo.pkg.sub.mod", 4, "", "demo"),
        ("demo.pkg.sub.mod", 9, "", "demo"),
        // Past the root, a name is itself.
        ("demo.pkg.sub.mod", 9, "a", "a"),
        // A package's own file stands for its folder.
        ("demo.pkg.sub", 1, "", "demo.pkg.sub"),
        ("demo.pkg.sub", 2, "a", "demo.pkg.a"),
        ("demo.stubs", 1, "a", "demo.stubs.a"),
        // No folder of it holds an `__init__`.
        ("demo.pkg", 1, "a", "demo.a"),
        ("demo", 1, "a", "a"),
    ];
    for (module_qn, dots, name, target) in expected {
        assert_eq!(
            project.relative(module_qn, dots, name),
            target,
            "{dots} dots and {name:?} in {module_qn}"
        );
    }
}
