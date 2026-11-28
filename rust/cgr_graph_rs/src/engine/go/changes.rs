//! Go's part of change detection (docs/reports/PHASE3_GO.md, section 4):
//! the same-folder rule, a port of `_go_package_siblings` in
//! `codebase_rag/graph_updater.py`.
//!
//! A Go method hangs off its receiver type, which another file of the
//! package may declare, so a file a sync re-parses or deletes re-parses
//! every walked Go file beside it (#2483): the type's methods, and a build's
//! declarations of one among them, come back as a fresh index has them. A
//! folder is a package here whatever the files' clauses say, so an external
//! `_test` package and every build variant beside the file re-parse with it.

use std::collections::BTreeSet;

/// A Go file's extension (`cs.EXT_GO`), matched as `str.endswith` matches.
const GO_EXTENSION: &str = ".go";
const SEPARATOR: char = '/';
const CURRENT: &str = ".";
/// Two leading separators are a root of their own to POSIX, and pathlib
/// keeps them; one, or three and more, are the root.
const DOUBLE_ROOT: &str = "//";
const ROOT: &str = "/";

/// `PurePosixPath(key).parent.as_posix()`: the folder a file's path from
/// the root names, `.` for the root.
fn posix_parent(key: &str) -> String {
    let root = match key.len() - key.trim_start_matches(SEPARATOR).len() {
        0 => "",
        2 => DOUBLE_ROOT,
        _ => ROOT,
    };
    let parts: Vec<&str> = key
        .split(SEPARATOR)
        .filter(|part| !part.is_empty() && *part != CURRENT)
        .collect();
    let parent = parts[..parts.len().saturating_sub(1)].join(ROOT);
    match (root.is_empty(), parent.is_empty()) {
        (true, true) => CURRENT.to_owned(),
        (true, false) => parent,
        (false, _) => format!("{root}{parent}"),
    }
}

/// The walked Go files beside a Go file of `changed` (the keys a sync
/// re-parses or deletes, each a path from the root), sorted as Python sorts
/// `str`: every key of `walked` that is a Go file in the folder of a Go
/// file of `changed` and is not itself in `changed`.
pub fn package_siblings<C, W>(changed: &[C], walked: &[W]) -> Vec<String>
where
    C: AsRef<str>,
    W: AsRef<str>,
{
    let changed: BTreeSet<&str> = changed.iter().map(AsRef::as_ref).collect();
    let folders: BTreeSet<String> = changed
        .iter()
        .filter(|key| key.ends_with(GO_EXTENSION))
        .map(|key| posix_parent(key))
        .collect();
    let siblings: BTreeSet<&str> = walked
        .iter()
        .map(AsRef::as_ref)
        .filter(|key| {
            !changed.contains(key)
                && key.ends_with(GO_EXTENSION)
                && folders.contains(&posix_parent(key))
        })
        .collect();
    siblings.into_iter().map(str::to_owned).collect()
}

#[cfg(test)]
mod tests {
    use super::{package_siblings, posix_parent};

    /// A repository's walk: two packages with build variants, an external
    /// test package, a nested package, a root package and files of other
    /// languages.
    const WALKED: [&str; 14] = [
        "go.mod",
        "main.go",
        "doc.md",
        "p/a.go",
        "p/a_linux.go",
        "p/a_windows.go",
        "p/b.go",
        "p/b_test.go",
        "p/export_test.go",
        "p/notes.txt",
        "p/sub/c.go",
        "q/d.go",
        "q/e.go",
        "q/script.py",
    ];

    fn siblings(changed: &[&str]) -> Vec<String> {
        package_siblings(changed, &WALKED)
    }

    #[test]
    fn a_changed_file_brings_every_go_file_of_its_folder() {
        assert_eq!(
            siblings(&["p/b.go"]),
            [
                "p/a.go",
                "p/a_linux.go",
                "p/a_windows.go",
                "p/b_test.go",
                "p/export_test.go"
            ]
        );
        // Not a nested folder, nor a file of another language.
        assert_eq!(siblings(&["q/d.go"]), ["q/e.go"]);
        assert_eq!(siblings(&["main.go"]), Vec::<String>::new());
    }

    #[test]
    fn a_deleted_file_brings_its_folder_though_the_walk_no_longer_holds_it() {
        assert_eq!(siblings(&["q/gone.go"]), ["q/d.go", "q/e.go"]);
        // A whole folder gone brings nothing: no walked file is left there.
        assert_eq!(siblings(&["r/gone.go"]), Vec::<String>::new());
    }

    #[test]
    fn a_new_file_brings_the_files_already_there() {
        assert_eq!(
            package_siblings(&["q/new.go"], &[WALKED.as_slice(), &["q/new.go"]].concat()),
            ["q/d.go", "q/e.go"]
        );
    }

    #[test]
    fn a_moved_file_brings_both_folders() {
        // Deleted from `p/sub`, added to `q`: both packages re-parse.
        let walked: Vec<&str> = WALKED
            .iter()
            .copied()
            .filter(|key| *key != "p/sub/c.go")
            .chain(["p/sub/other.go", "q/c.go"])
            .collect();
        assert_eq!(
            package_siblings(&["p/sub/c.go", "q/c.go"], &walked),
            ["p/sub/other.go", "q/d.go", "q/e.go"]
        );
    }

    #[test]
    fn build_variants_and_test_packages_are_siblings_of_each_other() {
        // A build variant brings the other builds' files and the tests.
        assert_eq!(
            siblings(&["p/a_linux.go"]),
            [
                "p/a.go",
                "p/a_windows.go",
                "p/b.go",
                "p/b_test.go",
                "p/export_test.go"
            ]
        );
        // An external `_test` package's file brings the package it tests.
        assert_eq!(
            siblings(&["p/b_test.go", "p/export_test.go"]),
            ["p/a.go", "p/a_linux.go", "p/a_windows.go", "p/b.go"]
        );
    }

    #[test]
    fn files_of_other_languages_bring_nothing() {
        assert_eq!(
            siblings(&["p/notes.txt", "go.mod", "q/script.py"]),
            Vec::<String>::new()
        );
        assert_eq!(siblings(&[]), Vec::<String>::new());
    }

    #[test]
    fn every_changed_file_is_left_out_and_each_sibling_named_once() {
        assert_eq!(
            siblings(&["p/a.go", "p/b.go", "q/d.go", "p/a.go"]),
            [
                "p/a_linux.go",
                "p/a_windows.go",
                "p/b_test.go",
                "p/export_test.go",
                "q/e.go"
            ]
        );
    }

    #[test]
    fn siblings_sort_as_python_sorts_str() {
        let walked = ["x/Z.go", "x/a.go", "x/\u{e9}.go", "x/_.go", "x/0.go"];
        assert_eq!(
            package_siblings(&["x/new.go"], &walked),
            ["x/0.go", "x/Z.go", "x/_.go", "x/a.go", "x/\u{e9}.go"]
        );
    }

    #[test]
    fn a_folder_is_named_as_pure_posix_path_names_its_parent() {
        for (key, parent) in [
            ("a.go", "."),
            ("./a.go", "."),
            ("p/a.go", "p"),
            ("p//q/./a.go", "p/q"),
            ("/a.go", "/"),
            ("/p/a.go", "/p"),
            ("//p/a.go", "//p"),
            ("///p/a.go", "/p"),
        ] {
            assert_eq!(posix_parent(key), parent, "{key}");
        }
        // The extension matches as `endswith` does: case and all.
        assert_eq!(
            package_siblings(&["p/A.GO"], &["p/b.go"]),
            Vec::<String>::new()
        );
    }
}
