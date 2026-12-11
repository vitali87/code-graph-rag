//! Go's part of change detection (docs/reports/PHASE3_GO.md, section 4):
//! the files a sync re-parses beside the Go files it re-parses or deletes, a
//! port of `_go_package_siblings` and of the use `_queue_callable_flow_closure`
//! makes of `_go_member_owner_keys` in `codebase_rag/graph_updater.py`.
//!
//! A Go method hangs off its receiver type, which another file of the
//! package may declare (#2483). A Go file whose source changed, or that is
//! new or deleted, can pair with any file beside it in a way the graph does
//! not hold yet, so it re-parses every walked Go file in its folder: the
//! type's methods, and a build's declarations of one among them, come back
//! as a fresh index has them. A folder is a package here whatever the
//! files' clauses say, so an external `_test` package and every build
//! variant beside the file re-parse with it.
//!
//! A Go file re-parsed unchanged, as another file's dependent, pairs only as
//! the graph says (#3781): it brings the files declaring the types its
//! methods hang off, whose re-parse alone deletes those methods' old nodes.
//! The graph is Python's to read, so the pairs come in as data. The other
//! direction, the files hanging methods on a re-parsed file's types, is the
//! shared foreign-member rule, which C++'s out-of-line members go through
//! too and which stays in Python with the other shared rules.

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

/// The files a sync re-parses beside the Go files it re-parses or deletes,
/// each a path from the root, sorted as Python sorts `str`: every key of
/// `walked` that is
///
/// - a Go file in the folder of a Go file of `changed`, the files whose
///   source changed, the new ones and the deleted ones; or
/// - the owner of a pair of `owners` whose member is a Go file of
///   `reparsed`, the files the sync re-parses. A pair is a file declaring a
///   method and the file declaring the method's type, as the graph holds
///   them.
///
/// and is not itself in `changed` or `reparsed`.
pub fn package_siblings<C, R, M, O, W>(
    changed: &[C],
    reparsed: &[R],
    owners: &[(M, O)],
    walked: &[W],
) -> Vec<String>
where
    C: AsRef<str>,
    R: AsRef<str>,
    M: AsRef<str>,
    O: AsRef<str>,
    W: AsRef<str>,
{
    let changed: BTreeSet<&str> = changed.iter().map(AsRef::as_ref).collect();
    let reparsed: BTreeSet<&str> = reparsed.iter().map(AsRef::as_ref).collect();
    let folders: BTreeSet<String> = changed
        .iter()
        .filter(|key| key.ends_with(GO_EXTENSION))
        .map(|key| posix_parent(key))
        .collect();
    let owned: BTreeSet<&str> = owners
        .iter()
        .filter(|(member, _owner)| {
            let member = member.as_ref();
            member.ends_with(GO_EXTENSION) && reparsed.contains(member)
        })
        .map(|(_member, owner)| owner.as_ref())
        .collect();
    let siblings: BTreeSet<&str> = walked
        .iter()
        .map(AsRef::as_ref)
        .filter(|key| {
            !changed.contains(key)
                && !reparsed.contains(key)
                && (owned.contains(key)
                    || (key.ends_with(GO_EXTENSION) && folders.contains(&posix_parent(key))))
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

    const NO_PAIRS: [(&str, &str); 0] = [];

    fn siblings(changed: &[&str]) -> Vec<String> {
        package_siblings(changed, &[] as &[&str], &NO_PAIRS, &WALKED)
    }

    /// The files beside `reparsed`, Go files re-parsed with their source
    /// unchanged, given the graph's (member, owner) pairs.
    fn owners_of(reparsed: &[&str], owners: &[(&str, &str)]) -> Vec<String> {
        package_siblings(&[] as &[&str], reparsed, owners, &WALKED)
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
            package_siblings(
                &["q/new.go"],
                &[] as &[&str],
                &NO_PAIRS,
                &[WALKED.as_slice(), &["q/new.go"]].concat()
            ),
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
            package_siblings(
                &["p/sub/c.go", "q/c.go"],
                &[] as &[&str],
                &NO_PAIRS,
                &walked
            ),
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
    fn an_unchanged_file_brings_only_the_files_its_methods_hang_off() {
        // b.go's methods hang off types in a.go and a_linux.go: those two
        // come, the rest of the folder does not.
        let pairs = [("p/b.go", "p/a.go"), ("p/b.go", "p/a_linux.go")];
        assert_eq!(owners_of(&["p/b.go"], &pairs), ["p/a.go", "p/a_linux.go"]);
        // With no pair in the graph, an unchanged file brings nothing.
        assert_eq!(owners_of(&["p/b.go"], &NO_PAIRS), Vec::<String>::new());
        // A pair is taken as the graph holds it, whatever the owner's
        // extension, as the queue that reads the graph in Python takes it.
        assert_eq!(
            owners_of(&["p/b.go"], &[("p/b.go", "p/notes.txt")]),
            ["p/notes.txt"]
        );
    }

    #[test]
    fn only_the_pairs_of_a_reparsed_go_file_count() {
        // A pair of a file the sync does not re-parse.
        assert_eq!(
            owners_of(&["q/d.go"], &[("p/b.go", "p/a.go")]),
            Vec::<String>::new()
        );
        // A pair of a re-parsed file of another language.
        assert_eq!(
            owners_of(&["q/script.py"], &[("q/script.py", "q/d.go")]),
            Vec::<String>::new()
        );
        // The owner's side brings nothing: the files hanging methods on a
        // re-parsed file's types are the shared foreign-member rule's.
        assert_eq!(
            owners_of(&["p/a.go"], &[("p/b.go", "p/a.go")]),
            Vec::<String>::new()
        );
    }

    #[test]
    fn an_owner_already_reparsed_or_no_longer_walked_is_not_named() {
        let pairs = [
            ("p/b.go", "p/a.go"),
            ("p/b.go", "p/gone.go"),
            ("p/b.go", "q/d.go"),
        ];
        assert_eq!(owners_of(&["p/b.go", "p/a.go"], &pairs), ["q/d.go"]);
        // Each named once, however many pairs name it.
        assert_eq!(
            owners_of(
                &["p/b.go", "p/b_test.go"],
                &[("p/b.go", "q/e.go"), ("p/b_test.go", "q/e.go")]
            ),
            ["q/e.go"]
        );
    }

    #[test]
    fn a_changed_file_brings_its_folder_and_a_reparsed_one_its_owners() {
        // q/d.go changed; p/b.go re-parses unchanged as its dependent.
        assert_eq!(
            package_siblings(
                &["q/d.go"],
                &["q/d.go", "p/b.go"],
                &[("p/b.go", "p/a_windows.go")],
                &WALKED
            ),
            ["p/a_windows.go", "q/e.go"]
        );
        // A deleted file brings its folder; the re-parsed files are left
        // out of it.
        assert_eq!(
            package_siblings(&["q/gone.go"], &["q/d.go"], &NO_PAIRS, &WALKED),
            ["q/e.go"]
        );
    }

    #[test]
    fn siblings_sort_as_python_sorts_str() {
        let walked = ["x/Z.go", "x/a.go", "x/\u{e9}.go", "x/_.go", "x/0.go"];
        assert_eq!(
            package_siblings(&["x/new.go"], &[] as &[&str], &NO_PAIRS, &walked),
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
            package_siblings(&["p/A.GO"], &[] as &[&str], &NO_PAIRS, &["p/b.go"]),
            Vec::<String>::new()
        );
    }
}
