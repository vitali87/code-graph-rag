//! The driver's parts against what `frontend.py` does with the same input;
//! `codebase_rag/tests/test_engine_go_types.py` holds the whole driver to
//! `frontend.py` itself, on real and fake toolchains.

use std::collections::HashSet;
use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use super::build::NoHelper;
use super::events::{self, Events, Field};
use super::goflags::{self, GOFLAGS};
use super::payload::{self, InRepoModules, Pair, Position, SiteKey};
use super::process::Env;
use super::pypath::posix_relative;
#[cfg(unix)]
use super::pypath::{dirname, is_within, join, normpath, parts_below};
use super::pytext::{int_of_str, list_repr, repr, seconds_text, shlex_join, shlex_quote};
use super::{build, overlay, Limits};

/// A folder of its own under the system's temporary folder, removed after.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Scratch {
        let path = std::env::temp_dir().join(format!(
            "cgr-gotypes-test-{name}-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Scratch(path)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn read(stdout: &str) -> (Option<payload::Facts>, Events) {
    read_with(stdout, "", &InRepoModules::new())
}

fn read_with(
    stdout: &str,
    stderr: &str,
    in_repo: &InRepoModules,
) -> (Option<payload::Facts>, Events) {
    let mut events = Events::default();
    let facts = payload::read_output(stdout.as_bytes(), stderr.as_bytes(), in_repo, &mut events);
    (facts, events)
}

fn site(file: &str, line: i64, col: i64, name: &str) -> SiteKey {
    SiteKey {
        file: file.to_owned(),
        line,
        col,
        name: name.to_owned(),
    }
}

const FULL: &str = r#"{"calls": [{"file": "a.go", "line": 3, "col": 2, "name": "F", "tfile": "b.go", "tline": 1, "tcol": 5}], "externals": [{"file": "a.go", "line": 4, "col": 1, "name": "Println"}], "implements": [{"file": "a.go", "line": 7, "col": 5, "ifile": "i.go", "iline": 2, "icol": 5}], "checked": ["a.go", "b.go"], "compared": [{"file": "a.go", "line": 7, "col": 5}]}"#;

#[test]
fn a_payload_reads_into_every_section() {
    let (facts, events) = read(&format!("progress\n\n{FULL}\n\n"));
    let facts = facts.unwrap();
    assert!(events.0.is_empty());
    assert_eq!(
        facts.call_sites[&site("a.go", 3, 2, "F")],
        payload::Callee {
            name: "F".into(),
            file: "b.go".into(),
            line: 1,
            col: 5
        }
    );
    assert!(facts
        .external_sites
        .contains(&site("a.go", 4, 1, "Println")));
    assert_eq!(
        facts.implements,
        vec![Pair {
            implementer: Position {
                file: "a.go".into(),
                line: 7,
                col: 5
            },
            interface: Position {
                file: "i.go".into(),
                line: 2,
                col: 5
            },
        }]
    );
    assert_eq!(
        facts
            .checked_files
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>(),
        ["a.go", "b.go"]
    );
    assert_eq!(
        facts.compared_types.iter().collect::<Vec<_>>(),
        [&Position {
            file: "a.go".into(),
            line: 7,
            col: 5
        }]
    );
}

#[test]
fn every_failure_refuses_the_whole_answer_with_pythons_error() {
    for stdout in [
        "",
        "  \n\t\n",
        "not json",
        "[1, 2, 3]",
        r#"{"calls": [{"file": "s.go"}]}"#,
        r#"{"calls": null}"#,
        r#"{"calls": "ab"}"#,
        r#"{"calls": {"a": 1}}"#,
        r#"{"calls": [[1]]}"#,
        r#"{"checked": [1]}"#,
        r#"{"checked": null}"#,
        r#"{"compared": [{"file": "a.go", "line": "x", "col": 1}]}"#,
        r#"{"implements": [{"file": "a", "line": 1, "col": 1, "ifile": "b", "iline": 1, "icol": NaN}]}"#,
        r#"{"implements": [{"file": "a", "line": 1, "col": 1, "ifile": "b", "iline": 1, "icol": Infinity}]}"#,
        r#"{"calls": []} trailing"#,
        "panic: boom\n",
        r#"{"checked": ["a.go", 7]}"#,
        r#"{"compared": [{"file": "a.go"}]}"#,
    ] {
        let (facts, events) = read(stdout);
        assert!(facts.is_none(), "{stdout:?} was read");
        assert_eq!(events.keys(), vec![events::PARSE_FAILED], "{stdout:?}");
        assert_eq!(events.0[0].level, events::Level::Error);
    }
}

#[test]
fn a_payload_without_sections_is_empty_facts() {
    // An older helper build (a stale cached binary) may write no section:
    // each defaults to empty rather than failing, and no file listed is no
    // file type-checked, so every pair keeps the name match.
    let (facts, events) = read("{}");
    let facts = facts.unwrap();
    assert!(events.0.is_empty());
    assert!(facts.call_sites.is_empty());
    assert!(facts.external_sites.is_empty());
    assert!(facts.implements.is_empty());
    assert!(facts.checked_files.is_empty());
    assert!(facts.compared_types.is_empty());
}

#[test]
fn a_section_iterates_as_python_iterates_its_value() {
    // An empty dict or str iterates nothing; a str's characters and a
    // dict's keys are files, as `_checked_file` takes any str.
    let (facts, _) = read(r#"{"calls": {}, "externals": "", "checked": "ab", "compared": []}"#);
    let facts = facts.unwrap();
    assert!(facts.call_sites.is_empty());
    let checked: Vec<&str> = facts.checked_files.iter().map(String::as_str).collect();
    assert_eq!(checked, ["a", "b"]);
    let (facts, _) = read(r#"{"checked": {"x.go": 1, "y.go": 2, "x.go": 3}}"#);
    assert_eq!(facts.unwrap().checked_files.len(), 2);
}

#[test]
fn a_position_is_converted_as_int_converts_it() {
    let one = |value: &str| {
        let (facts, _) = read(&format!(
            r#"{{"externals": [{{"file": "a", "line": {value}, "col": 0, "name": "F"}}]}}"#
        ));
        facts.map(|facts| facts.external_sites.iter().next().unwrap().line)
    };
    assert_eq!(one("true"), Some(1));
    assert_eq!(one("3.9"), Some(3));
    assert_eq!(one("-3.9"), Some(-3));
    assert_eq!(one("\" 1_000 \""), Some(1000));
    assert_eq!(one("\"+7\""), Some(7));
    assert_eq!(one("1e2"), Some(100));
    assert_eq!(one("-0"), Some(0));
    for refused in [
        "\"1__0\"", "\"_1\"", "\"1.0\"", "null", "[1]", "\"\"", "NaN", "1e400",
    ] {
        assert_eq!(one(refused), None, "{refused}");
    }
}

#[test]
fn the_last_member_of_a_name_holds_and_the_last_call_site_wins() {
    let (facts, _) = read(
        r#"{"calls": [{"file": "a", "line": 1, "col": 1, "name": "F", "tfile": "x", "tline": 1, "tcol": 1, "tfile": "y"}, {"file": "a", "line": 1, "col": 1, "name": "F", "tfile": "z", "tline": 2, "tcol": 2}]}"#,
    );
    let facts = facts.unwrap();
    assert_eq!(facts.call_sites.len(), 1);
    assert_eq!(facts.call_sites[&site("a", 1, 1, "F")].file, "z");
}

#[test]
fn an_external_site_into_an_in_repo_module_is_dropped_before_its_keys_are_read() {
    let scratch = Scratch::new("inrepo");
    let lib = scratch.0.join("lib");
    fs::create_dir_all(&lib).unwrap();
    let mut in_repo = InRepoModules::new();
    in_repo.insert(
        "example.com/lib".into(),
        HashSet::from([crate::engine::state::resolve(&lib)]),
    );
    let stdout = format!(
        r#"{{"externals": [{{"module": "example.com/lib"}}, {{"module": "example.com/lib", "dir": {dir:?}}}, {{"file": "a", "line": 1, "col": 1, "name": "G", "module": "example.com/lib", "dir": "/elsewhere"}}]}}"#,
        dir = lib.join(".").join("..").join("lib").to_str().unwrap()
    );
    let (facts, _) = read_with(&stdout, "", &in_repo);
    let facts = facts.unwrap();
    assert_eq!(facts.external_sites.len(), 1);
    assert!(facts.external_sites.contains(&site("a", 1, 1, "G")));
    let (facts, events) = read_with(
        r#"{"externals": [{"module": "example.com/lib", "dir": "a\u0000b"}]}"#,
        "",
        &in_repo,
    );
    assert!(facts.is_none());
    assert_eq!(events.keys(), vec![events::PARSE_FAILED]);
}

#[test]
fn a_sibling_module_s_declarations_are_read_and_a_published_copy_s_are_not() {
    let scratch = Scratch::new("sibling");
    let lib = scratch.0.join("lib");
    fs::create_dir_all(&lib).unwrap();
    let in_repo = InRepoModules::from([(
        "example.com/lib".into(),
        HashSet::from([crate::engine::state::resolve(&lib)]),
    )]);
    let answer = |dir: &str| {
        let stdout = format!(
            r#"{{"externals": [{{"file": "a.go", "line": 1, "col": 2, "name": "F", "module": "example.com/lib", "dir": {dir:?}, "tfile": "../lib/f.go", "tline": 3, "tcol": 5}}], "implements": [{{"file": "a.go", "line": 7, "col": 5, "ifile": "../lib/i.go", "iline": 2, "icol": 5, "imodule": "example.com/lib", "idir": {dir:?}}}], "refuted": [{{"file": "../lib/t.go", "line": 9, "col": 5, "module": "example.com/lib", "dir": {dir:?}, "ifile": "a.go", "iline": 8, "icol": 5}}]}}"#
        );
        read_with(&stdout, "", &in_repo).0.unwrap().prefixed("app")
    };
    let here = answer(lib.to_str().unwrap());
    let callee = &here.call_sites[&site("app/a.go", 1, 2, "F")];
    assert_eq!(
        (callee.file.as_str(), callee.line, callee.col),
        ("lib/f.go", 3, 5)
    );
    assert!(here.external_sites.is_empty());
    assert_eq!(here.implements[0].implementer.file, "app/a.go");
    assert_eq!(here.implements[0].interface.file, "lib/i.go");
    assert_eq!(here.refuted[0].implementer.file, "lib/t.go");
    assert_eq!(here.refuted[0].interface.file, "app/a.go");

    let published = answer("/cache/lib");
    assert!(published.call_sites.is_empty());
    assert!(published.implements.is_empty());
    assert!(published.refuted.is_empty());
    assert_eq!(published.external_sites.len(), 1);
}

#[test]
fn an_empty_answer_with_diagnostics_is_warned_of() {
    let (facts, events) = read_with(
        r#"{"calls": []}"#,
        "  go: build tag\r\n",
        &InRepoModules::new(),
    );
    assert!(facts.is_some());
    assert_eq!(events.keys(), vec![events::NO_FACTS]);
    assert_eq!(
        events.0[0].fields,
        vec![("stderr", Field::Text("go: build tag".into()))]
    );
    let (_, events) = read_with(r#"{"checked": ["a"]}"#, "", &InRepoModules::new());
    assert!(events.0.is_empty());
}

#[test]
fn output_is_read_as_subprocess_decodes_it() {
    // A line ends at NEL as `str.splitlines` ends one, so a JSON line
    // holding one is cut in two.
    let (facts, _) = read("{\"checked\": [\"a\u{85}b\"]}");
    assert!(facts.is_none());
    // Output that is not UTF-8, on either stream, is a failed run (#3792).
    for (stdout, stderr) in [
        (&b"{\"checked\": [\"\xff\"]}"[..], &b""[..]),
        (&b"{}"[..], &b"caf\xe9\n"[..]),
    ] {
        let mut events = Events::default();
        let facts = payload::read_output(stdout, stderr, &InRepoModules::new(), &mut events);
        assert!(facts.is_none());
        assert_eq!(events.keys(), vec![events::RUN_NOT_UTF8]);
        assert!(events.0[0].fields.is_empty());
    }
    let (_, events) = read_with("garbage", "a\r\nb\rc", &InRepoModules::new());
    assert_eq!(
        events.0[0].fields[1],
        ("stderr", Field::Text("a\nb\nc".into()))
    );
}

#[test]
fn facts_below_an_anchor_are_spelled_from_the_root() {
    let (facts, _) = read(FULL);
    let facts = facts.unwrap().prefixed("sub/tool");
    assert!(facts
        .call_sites
        .contains_key(&site("sub/tool/a.go", 3, 2, "F")));
    assert_eq!(
        facts.call_sites[&site("sub/tool/a.go", 3, 2, "F")].file,
        "sub/tool/b.go"
    );
    assert!(facts.checked_files.contains("sub/tool/b.go"));
    assert_eq!(facts.implements[0].interface.file, "sub/tool/i.go");
}

#[test]
fn ints_strs_and_commands_are_spelled_as_python_spells_them() {
    assert_eq!(int_of_str("\u{3000}12\u{1f}"), Some(12));
    assert_eq!(int_of_str("12_"), None);
    assert_eq!(int_of_str("- 1"), None);
    assert_eq!(int_of_str("99999999999999999999"), None);
    assert_eq!(repr("a'b"), "\"a'b\"");
    assert_eq!(repr("a'\"b"), "'a\\'\"b'");
    assert_eq!(
        repr("t\u{7}\u{e9}\u{a0}\u{2028}\u{10fcff}"),
        "'t\\x07\u{e9}\\xa0\\u2028\\udcff'"
    );
    assert_eq!(
        list_repr(&["/x/gotypes".into(), "/r".into()]),
        "['/x/gotypes', '/r']"
    );
    assert_eq!(shlex_quote(""), "''");
    assert_eq!(shlex_quote("a b'c"), "'a b'\"'\"'c'");
    assert_eq!(
        shlex_join(&["/usr/bin/go".into(), "mod".into(), "é".into()]),
        "/usr/bin/go mod 'é'"
    );
    assert_eq!(seconds_text(Duration::from_secs(900)), "900");
    assert_eq!(seconds_text(Duration::from_millis(500)), "0.5");
}

#[cfg(unix)]
#[test]
fn paths_are_spelled_as_posixpath_spells_them() {
    let p = |s: &str| PathBuf::from(s);
    assert_eq!(normpath(&p("")), p("."));
    assert_eq!(normpath(&p("/a/./b/../c/")), p("/a/c"));
    assert_eq!(normpath(&p("//a//b")), p("//a/b"));
    assert_eq!(normpath(&p("///a")), p("/a"));
    assert_eq!(normpath(&p("../a/..")), p(".."));
    assert_eq!(normpath(&p("/..")), p("/"));
    assert_eq!(join(&p("/a"), &p("/b")), p("/b"));
    assert_eq!(join(&p("/a/"), &p("b")), p("/a/b"));
    assert_eq!(dirname(&p("/a/b")), p("/a"));
    assert_eq!(dirname(&p("/a")), p("/"));
    assert_eq!(dirname(&p("//a")), p("//"));
    assert!(is_within(&p("/r"), &p("/r/x")));
    assert!(is_within(&p("/"), &p("/x")));
    assert!(!is_within(&p("/r"), &p("/rx")));
    assert_eq!(
        parts_below(&p("/r"), &p("/r/a/b")),
        [p("a"), p("b")].map(|x| x.into_os_string())
    );
}

#[cfg(unix)]
#[test]
fn realpath_follows_links_as_posixpath_does() {
    use super::pypath::realpath;
    use std::os::unix::fs::symlink;
    let scratch = Scratch::new("realpath");
    let root = crate::engine::state::resolve(&scratch.0);
    fs::create_dir_all(root.join("d")).unwrap();
    symlink("d", root.join("l")).unwrap();
    symlink("missing/../d", root.join("m")).unwrap();
    symlink("loop", root.join("loop")).unwrap();
    assert_eq!(realpath(&root.join("l")).unwrap(), root.join("d"));
    // `..` is taken back lexically, past a part that does not exist.
    assert_eq!(realpath(&root.join("m")).unwrap(), root.join("d"));
    assert_eq!(realpath(&root.join("loop")).unwrap(), root.join("loop"));
}

#[cfg(unix)]
fn mkfifo(path: &Path) {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    let name = CString::new(path.as_os_str().as_bytes()).unwrap();
    // SAFETY: a valid NUL-terminated path.
    assert_eq!(unsafe { libc::mkfifo(name.as_ptr(), 0o644) }, 0);
}

/// The special entries the repository's listing finds under `root`,
/// sorted, and the events it gives.
#[cfg(unix)]
fn listed(root: &Path, limits: &Limits) -> (Vec<PathBuf>, Events) {
    let mut events = Events::default();
    let mut found = overlay::special_files(root, limits, &mut events);
    found.sort();
    (found, events)
}

#[cfg(unix)]
#[test]
fn a_listing_finds_each_pipe_and_link_to_one_and_follows_a_linked_folder() {
    // A link to a folder is followed, as Go opens a package behind one by
    // the link's spelling (#3814); a link to a file, and a dangling one,
    // are passed.
    use std::os::unix::fs::symlink;
    let scratch = Scratch::new("listing");
    let root = &scratch.0;
    fs::create_dir_all(root.join("sub/deeper")).unwrap();
    fs::write(root.join("a.go"), "package a\n").unwrap();
    mkfifo(&root.join("zz.go"));
    mkfifo(&root.join("sub/deeper/zz.go"));
    symlink(root.join("zz.go"), root.join("yy.go")).unwrap();
    symlink("a.go", root.join("alias.go")).unwrap();
    symlink("sub", root.join("linkdir")).unwrap();
    symlink("missing.go", root.join("dangling.go")).unwrap();
    let (found, events) = listed(root, &quick());
    assert_eq!(
        found,
        vec![
            root.join("linkdir/deeper/zz.go"),
            root.join("sub/deeper/zz.go"),
            root.join("yy.go"),
            root.join("zz.go")
        ]
    );
    assert!(events.0.is_empty());
}

#[cfg(unix)]
#[test]
fn a_linked_folder_is_listed_under_each_spelling_and_a_loop_ends() {
    // A folder two links reach is listed through each; a link back to a
    // folder on its way down, its own or by a cycle of two, stops (#3814):
    // `a/to_b` is `b`, whose `to_a` leads back to `a`, so only `b/to_a`
    // lists `a`.
    use std::os::unix::fs::symlink;
    let scratch = Scratch::new("linked");
    let (shared, root) = (scratch.0.join("shared"), scratch.0.join("repo"));
    fs::create_dir_all(&shared).unwrap();
    mkfifo(&shared.join("zz.go"));
    fs::create_dir_all(root.join("a")).unwrap();
    fs::create_dir_all(root.join("b")).unwrap();
    mkfifo(&root.join("a/p.go"));
    symlink(&shared, root.join("link_one")).unwrap();
    symlink(&shared, root.join("link_two")).unwrap();
    symlink(root.join("a"), root.join("a/self_loop")).unwrap();
    symlink(root.join("b"), root.join("a/to_b")).unwrap();
    symlink(root.join("a"), root.join("b/to_a")).unwrap();
    let (found, events) = listed(&root, &quick());
    assert_eq!(
        found,
        vec![
            root.join("a/p.go"),
            root.join("b/to_a/p.go"),
            root.join("link_one/zz.go"),
            root.join("link_two/zz.go"),
        ]
    );
    assert!(events.0.is_empty());
}

#[cfg(unix)]
#[test]
fn each_linked_folder_is_cut_on_its_own_after_every_unlinked_one() {
    // A link to `/` is cut at the bound with one warning, and neither the
    // folders no link leads to nor a linked sibling lose a pipe (#3814).
    use std::os::unix::fs::symlink;
    let scratch = Scratch::new("capped");
    let (other, root) = (scratch.0.join("other"), scratch.0.join("repo"));
    fs::create_dir_all(root.join("real")).unwrap();
    mkfifo(&root.join("real/unlinked.go"));
    fs::create_dir_all(&other).unwrap();
    mkfifo(&other.join("linked.go"));
    symlink("/", root.join("a_to_root")).unwrap();
    symlink(&other, root.join("z_other")).unwrap();
    let limits = Limits {
        listing: 5,
        ..quick()
    };
    let (found, events) = listed(&root, &limits);
    assert!(found.contains(&root.join("real/unlinked.go")));
    assert!(found.contains(&root.join("z_other/linked.go")));
    assert_eq!(events.keys(), vec![events::REPLACE_LISTING_CUT]);
    assert_eq!(
        events.0[0].fields,
        vec![
            ("target", Field::Path(root.join("a_to_root"))),
            ("limit", Field::Int(5)),
        ]
    );
    // A `replace` folder's own listing, cut in `real`, lists no linked
    // folder: one warning, naming the folder.
    let short = Limits {
        listing: 3,
        ..quick()
    };
    let mut cut = Events::default();
    let bounded = overlay::bounded_special_entries(&root, &short, &mut cut);
    assert!(bounded.is_empty());
    assert_eq!(cut.keys(), vec![events::REPLACE_LISTING_CUT]);
    assert_eq!(cut.0[0].fields[0], ("target", Field::Path(root.clone())));
}

#[test]
fn the_overlay_is_written_as_json_dumps_writes_it() {
    let text = overlay::overlay_text(&[PathBuf::from("/r/zz.go"), PathBuf::from("/r/é.go")]);
    assert_eq!(text, r#"{"Replace": {"/r/zz.go": "", "/r/\u00e9.go": ""}}"#);
    assert!(overlay::overlay_without(&[]).unwrap().is_none());
    let written = overlay::overlay_without(&[PathBuf::from("/r/zz.go")])
        .unwrap()
        .unwrap();
    let file = written.file.clone();
    assert!(file.is_absolute());
    assert_eq!(
        fs::read_to_string(&file).unwrap(),
        r#"{"Replace": {"/r/zz.go": ""}}"#
    );
    drop(written);
    assert!(!file.exists());
}

/// The helper's go.mod at `go <version>`, in a folder of its own.
fn helper(scratch: &Scratch, version: &str) -> PathBuf {
    let helper = scratch.0.join("helper");
    fs::create_dir_all(&helper).unwrap();
    fs::write(helper.join("main.go"), "package main\n").unwrap();
    fs::write(
        helper.join("go.mod"),
        format!("module example.com/h\n\ngo {version}\n"),
    )
    .unwrap();
    fs::write(helper.join("go.sum"), "").unwrap();
    helper
}

#[test]
fn the_cache_is_keyed_by_the_helpers_floor() {
    let scratch = Scratch::new("cache");
    let home = scratch.0.join("home");
    let found = build::cache_dir(&home, &helper(&scratch, "1.27.2"));
    assert_eq!(found, home.join("go_gotypes-1.27.2"));
    fs::write(scratch.0.join("helper/go.mod"), "module x\n").unwrap();
    assert_eq!(
        build::cache_dir(&home, &scratch.0.join("helper")),
        home.join("go_gotypes-unknown")
    );
    assert_eq!(build::required_go_version(&scratch.0.join("nowhere")), None);
}

/// A `go` that answers `env GOVERSION` with `version`, and builds by
/// running `build` in the shell, as a script on `PATH` would.
#[cfg(unix)]
fn fake_go(scratch: &Scratch, version: &str, build: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    use std::sync::atomic::{AtomicUsize, Ordering};
    static NEXT_FAKE_GO: AtomicUsize = AtomicUsize::new(0);
    let id = NEXT_FAKE_GO.fetch_add(1, Ordering::Relaxed);
    let go = scratch.0.join(format!("go-{id}"));
    let script = format!(
        "#!/bin/sh\nif [ \"$1\" = env ]; then echo {version}; exit 0; fi\n\
         if [ \"$1\" = build ]; then out=\"$3\"; {build}; fi\nexit 1\n"
    );
    fs::write(&go, script).unwrap();
    fs::set_permissions(&go, fs::Permissions::from_mode(0o755)).unwrap();
    go
}

#[cfg(unix)]
fn quick() -> Limits {
    Limits {
        lock_poll: Duration::from_millis(10),
        ..Limits::default()
    }
}

#[cfg(unix)]
#[test]
fn an_old_go_is_named_once_and_never_built() {
    let scratch = Scratch::new("floor");
    let helper = helper(&scratch, "1.27.2");
    let go = fake_go(&scratch, "go1.27.1", "touch \"$out\"; exit 0");
    let mut events = Events::default();
    let built = build::build_tool(&go, &helper, &scratch.0.join("home"), &quick(), &mut events);
    assert_eq!(built, Err(NoHelper::Refused));
    assert_eq!(events.keys(), vec![events::TOOLCHAIN_TOO_OLD]);
    assert_eq!(
        events.0[0].fields,
        vec![
            ("required", Field::Text("1.27.2".into())),
            ("found", Field::Text("1.27.1".into()))
        ]
    );
    assert!(!scratch.0.join("home/go_gotypes-1.27.2/src").exists());
}

#[cfg(unix)]
#[test]
fn a_failed_build_is_remembered_and_not_retried() {
    let scratch = Scratch::new("failed");
    let helper = helper(&scratch, "1.27.2");
    let go = fake_go(&scratch, "go1.27.2", "echo 'go: broken' >&2; exit 1");
    let home = scratch.0.join("home");
    let mut events = Events::default();
    assert_eq!(
        build::build_tool(&go, &helper, &home, &quick(), &mut events),
        Err(NoHelper::Refused)
    );
    assert_eq!(events.keys(), vec![events::BUILD_FAILED]);
    assert_eq!(
        events.0[0].fields,
        vec![("stderr", Field::Text("go: broken".into()))]
    );
    let marker = home
        .join("go_gotypes-1.27.2")
        .join(build::BUILD_FAILED_MARKER);
    let written = fs::read_to_string(&marker).unwrap();
    let cache = home.join("go_gotypes-1.27.2");
    let settings = build::go_settings(&build::host_build_env(&cache), &cache.join("src"));
    assert!(
        written.starts_with(&format!(
            r#"{{"go_version": "go1.27.2", "go_settings": "{settings}", "failed_at": "#
        )),
        "unexpected marker: {written:?}"
    );
    let mut again = Events::default();
    assert_eq!(
        build::build_tool(&go, &helper, &home, &quick(), &mut again),
        Err(NoHelper::Refused)
    );
    assert_eq!(again.keys(), vec![events::BUILD_FAILED_EARLIER]);
    assert_eq!(again.0[0].fields[1], ("minutes", Field::Int(60)));
    // Past the hour, or under other Go settings, it is built again; a
    // marker without the settings is one written before #3806.
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs_f64();
    let other = "0".repeat(64);
    for stale in [
        format!(
            r#"{{"go_version": "go1.27.2", "go_settings": "{settings}", "failed_at": 1000.0}}"#
        ),
        format!(r#"{{"go_version": "go1.27.2", "go_settings": "{other}", "failed_at": {now}}}"#),
        format!(r#"{{"go_version": "go1.27.2", "failed_at": {now}}}"#),
    ] {
        fs::write(&marker, &stale).unwrap();
        let mut later = Events::default();
        assert_eq!(
            build::build_tool(&go, &helper, &home, &quick(), &mut later),
            Err(NoHelper::Refused)
        );
        assert_eq!(later.keys(), vec![events::BUILD_FAILED], "{stale}");
    }
}

#[cfg(unix)]
#[test]
fn a_built_helper_is_reused_and_a_timed_out_build_is_not_remembered() {
    let scratch = Scratch::new("built");
    let helper = helper(&scratch, "1.27.2");
    let home = scratch.0.join("home");
    let slow = fake_go(&scratch, "go1.27.2", "sleep 5");
    let limits = Limits {
        build: Duration::from_millis(200),
        ..quick()
    };
    let mut events = Events::default();
    assert_eq!(
        build::build_tool(&slow, &helper, &home, &limits, &mut events),
        Err(NoHelper::TimedOut)
    );
    assert_eq!(events.keys(), vec![events::BUILD_FAILED]);
    assert_eq!(
        events.0[0].fields,
        vec![("stderr", Field::Text("timed out after 0.2s".into()))]
    );
    let cache = home.join("go_gotypes-1.27.2");
    assert!(!cache.join(build::BUILD_FAILED_MARKER).exists());
    let go = fake_go(&scratch, "go1.27.2", "echo built > \"$out\"; exit 0");
    let mut events = Events::default();
    let binary = build::build_tool(&go, &helper, &home, &quick(), &mut events).unwrap();
    assert_eq!(binary, cache.join("out").join(build::BINARY_NAME));
    assert!(events.0.is_empty());
    assert_eq!(
        fs::read_to_string(cache.join("src/go.mod")).unwrap(),
        fs::read_to_string(helper.join("go.mod")).unwrap()
    );
    // Reused: a `go` that can no longer build still gets it.
    let broken = fake_go(&scratch, "go1.27.2", "exit 1");
    let mut events = Events::default();
    assert_eq!(
        build::build_tool(&broken, &helper, &home, &quick(), &mut events),
        Ok(binary)
    );
    assert!(events.0.is_empty());
}

#[cfg(unix)]
#[test]
fn a_held_lock_keeps_a_second_build_out_until_its_tries_run_out() {
    let scratch = Scratch::new("lock");
    let lock = scratch.0.join(build::BUILD_LOCK);
    // A process another test starts holds the lock's file, as every child
    // does between its fork and its exec, so a take is given a few tries.
    let take = |tries| {
        super::lock::acquire(
            &lock,
            &|| Ok(false),
            tries,
            Duration::from_millis(2),
            &mut Events::default(),
        )
        .unwrap()
    };
    let held = take(100).held.unwrap();
    let busy = take(3);
    assert!(busy.held.is_none());
    // Its holder's build may be done by the next run.
    assert!(busy.timed_out);
    // A wait that runs out says so, once.
    let mut events = Events::default();
    let waited = super::lock::acquire(
        &lock,
        &|| Ok(false),
        3,
        Duration::from_millis(10),
        &mut events,
    );
    assert!(waited.unwrap().held.is_none());
    assert_eq!(
        events.0,
        vec![events::Event {
            key: events::BUILD_LOCK_TIMED_OUT,
            level: events::Level::Warning,
            fields: vec![
                ("lock", Field::Path(lock.clone())),
                ("seconds", Field::Float(0.03))
            ],
        }]
    );
    // Another build producing the artifact meanwhile ends the wait.
    let fresh = super::lock::acquire(
        &lock,
        &|| Ok(true),
        100,
        Duration::from_millis(1),
        &mut Events::default(),
    );
    let fresh = fresh.unwrap();
    assert!(fresh.held.is_none());
    assert!(!fresh.timed_out);
    drop(held);
    assert!(take(100).held.is_some());
}

#[cfg(unix)]
#[test]
fn a_lock_that_cannot_be_created_is_given_up_at_once() {
    use std::os::unix::fs::symlink;
    let scratch = Scratch::new("unusable");
    // A file where the lock's folder must be, and a lock that is a link
    // into a folder that is not there.
    let folder = scratch.0.join("cache");
    fs::write(&folder, "").unwrap();
    let dangling = scratch.0.join("other").join(build::BUILD_LOCK);
    fs::create_dir_all(dangling.parent().unwrap()).unwrap();
    symlink(scratch.0.join("missing").join("x"), &dangling).unwrap();
    for (lock, error) in [
        (
            folder.join(build::BUILD_LOCK),
            format!("[Errno 17] File exists: '{}'", folder.display()),
        ),
        (
            dangling.clone(),
            format!(
                "[Errno 2] No such file or directory: '{}'",
                dangling.display()
            ),
        ),
    ] {
        let mut events = Events::default();
        let started = std::time::Instant::now();
        let taken = super::lock::acquire(
            &lock,
            &|| Ok(false),
            600,
            Duration::from_secs(1),
            &mut events,
        );
        let taken = taken.unwrap();
        assert!(taken.held.is_none());
        // It stays so for the next run.
        assert!(!taken.timed_out);
        assert!(started.elapsed() < Duration::from_secs(1));
        assert_eq!(events.keys(), vec![events::BUILD_LOCK_UNUSABLE]);
        assert_eq!(events.0[0].fields, vec![("error", Field::Text(error))]);
    }
}

#[cfg(unix)]
#[test]
fn a_folder_lock_of_a_dead_holder_is_cleared() {
    let scratch = Scratch::new("legacy");
    let lock = scratch.0.join(build::BUILD_LOCK);
    fs::create_dir_all(&lock).unwrap();
    // No process has this id: the kernel's ids stop well below it.
    fs::write(lock.join("pid"), "2147483000\n").unwrap();
    let taken = super::lock::acquire(
        &lock,
        &|| Ok(false),
        100,
        Duration::from_millis(2),
        &mut Events::default(),
    );
    assert!(taken.unwrap().held.is_some());
    assert!(lock.is_file());
    let live = scratch.0.join("live");
    fs::create_dir_all(&live).unwrap();
    fs::write(live.join("pid"), std::process::id().to_string()).unwrap();
    let waited = super::lock::acquire(
        &live,
        &|| Ok(false),
        2,
        Duration::from_millis(1),
        &mut Events::default(),
    );
    let waited = waited.unwrap();
    assert!(waited.held.is_none());
    assert!(waited.timed_out);
    assert!(live.is_dir());
}

/// A repository of `anchors` modules, each with a go.mod.
#[cfg(unix)]
fn repo(scratch: &Scratch, anchors: &[&str]) -> (PathBuf, Vec<(String, PathBuf)>) {
    let repo = scratch.0.join("repo");
    let modules = anchors
        .iter()
        .map(|anchor| {
            let folder = if anchor.is_empty() {
                repo.clone()
            } else {
                repo.join(anchor)
            };
            fs::create_dir_all(&folder).unwrap();
            let module = format!("example.com/{anchor}");
            fs::write(
                folder.join("go.mod"),
                format!("module {module}\n\ngo 1.22\n"),
            )
            .unwrap();
            (module, folder)
        })
        .collect();
    (repo, modules)
}

#[cfg(unix)]
#[test]
fn a_failed_anchor_degrades_only_itself() {
    let scratch = Scratch::new("anchors");
    let helper = helper(&scratch, "1.27.2");
    // The helper: the root's run crashes, `sub`'s answers, `slow` times out.
    let tool = "#!/bin/sh\ncase \"$1\" in\n*/sub) echo '{\"calls\": [{\"file\": \"s.go\", \"line\": 3, \"col\": 1, \"name\": \"Do\", \"tfile\": \"s.go\", \"tline\": 1, \"tcol\": 5}]}' ;;\n*/slow) sleep 5 ;;\n*) echo boom >&2; exit 2 ;;\nesac\n";
    let build = format!("cat > \"$out\" <<'EOF'\n{tool}EOF\nchmod +x \"$out\"; exit 0");
    let go = fake_go(&scratch, "go1.27.2", &build);
    let (repo, modules) = repo(&scratch, &["", "sub", "slow"]);
    let home = scratch.0.join("home");
    let request = super::Request {
        repo: &repo,
        modules: &modules,
        go: &go,
        helper: &helper,
        cgr_home: &home,
        ignored_dirs: &["vendor".to_owned()],
        limits: Limits {
            run: Duration::from_millis(300),
            ..quick()
        },
    };
    let outcome = super::type_facts(&request);
    let facts = outcome.facts;
    assert_eq!(facts.degraded_modules, [".", "slow"]);
    assert_eq!(facts.analysed_modules, ["sub"]);
    assert_eq!(
        facts.call_sites[&site("sub/s.go", 3, 1, "Do")].file,
        "sub/s.go"
    );
    let binary = home.join("go_gotypes-1.27.2/out/gotypes");
    let binary = binary.to_str().unwrap();
    let errors: Vec<_> = outcome
        .events
        .0
        .iter()
        .filter(|event| event.key == events::RUN_FAILED)
        .map(|event| event.fields[0].1.clone())
        .collect();
    assert_eq!(
        errors,
        vec![
            Field::Text("exit 2: boom".into()),
            Field::Text(format!(
                "Command '['{binary}', '{}']' timed out after 0.3 seconds",
                repo.join("slow").display()
            )),
        ]
    );
    assert_eq!(
        outcome.events.keys(),
        vec![
            events::RUN_FAILED,
            events::ANCHOR_DEGRADED,
            events::RUN_FAILED,
            events::ANCHOR_DEGRADED
        ]
    );
}

/// The type checker run over a repository of `anchors` with `go`, as
/// `type_facts` runs it: its degraded and analysed modules, and its
/// events' keys.
#[cfg(unix)]
fn run_with(
    scratch: &Scratch,
    go: &Path,
    anchors: &[&str],
    limits: Limits,
) -> (Vec<String>, Vec<String>, Vec<&'static str>) {
    let helper = helper(scratch, "1.27.2");
    let (repo, modules) = repo(scratch, anchors);
    let home = scratch.0.join("home");
    let request = super::Request {
        repo: &repo,
        modules: &modules,
        go,
        helper: &helper,
        cgr_home: &home,
        ignored_dirs: &[],
        limits,
    };
    let outcome = super::type_facts(&request);
    (
        outcome.facts.degraded_modules,
        outcome.facts.analysed_modules,
        outcome.events.keys(),
    )
}

#[cfg(unix)]
#[test]
fn a_build_or_a_wait_for_its_lock_that_runs_out_degrades_every_anchor() {
    // Time running out says nothing of the next run's, which builds again:
    // every module is recorded, so it reads each again (#1462). One
    // warning says why, and none repeats it per module.
    let scratch = Scratch::new("build-runs-out");
    let slow = fake_go(&scratch, "go1.27.2", "sleep 5");
    let limits = Limits {
        build: Duration::from_millis(200),
        ..quick()
    };
    let (degraded, analysed, keys) = run_with(&scratch, &slow, &["", "sub"], limits);
    assert_eq!(degraded, [".", "sub"]);
    assert!(analysed.is_empty());
    assert_eq!(keys, vec![events::BUILD_FAILED]);

    let scratch = Scratch::new("lock-runs-out");
    let go = fake_go(&scratch, "go1.27.2", "touch \"$out\"; exit 0");
    let lock = build::cache_dir(&scratch.0.join("home"), &helper(&scratch, "1.27.2"))
        .join(build::BUILD_LOCK);
    let held = super::lock::acquire(
        &lock,
        &|| Ok(false),
        100,
        Duration::from_millis(2),
        &mut Events::default(),
    )
    .unwrap()
    .held
    .unwrap();
    let limits = Limits {
        lock_tries: 3,
        lock_poll: Duration::from_millis(10),
        ..Limits::default()
    };
    let (degraded, analysed, keys) = run_with(&scratch, &go, &["", "sub"], limits);
    drop(held);
    assert_eq!(degraded, [".", "sub"]);
    assert!(analysed.is_empty());
    assert_eq!(keys, vec![events::BUILD_LOCK_TIMED_OUT]);
}

#[cfg(unix)]
#[test]
fn a_helper_the_next_run_is_refused_too_degrades_no_anchor() {
    // An old Go and a failed build hold for the next run as well: recorded,
    // every run would read the whole repository's Go again for nothing.
    for (version, build, key) in [
        (
            "go1.27.1",
            "touch \"$out\"; exit 0",
            events::TOOLCHAIN_TOO_OLD,
        ),
        (
            "go1.27.2",
            "echo 'go: broken' >&2; exit 1",
            events::BUILD_FAILED,
        ),
    ] {
        let scratch = Scratch::new("refused");
        let go = fake_go(&scratch, version, build);
        let (degraded, analysed, keys) = run_with(&scratch, &go, &["", "sub"], quick());
        assert!(degraded.is_empty(), "{key}");
        assert!(analysed.is_empty(), "{key}");
        assert_eq!(keys, vec![key]);
    }
}

#[test]
fn build_output_is_shown_as_backslashreplace_shows_it() {
    use super::pytext::backslashed_text;
    assert_eq!(backslashed_text(b"caf\xe9 ok\r\n"), "caf\\xe9 ok\n");
    // Each byte of a cut-off sequence is shown, and a valid one is kept.
    assert_eq!(
        backslashed_text(b"\xc3\xa9\xf0\x9f\x98"),
        "\u{e9}\\xf0\\x9f\\x98"
    );
}

#[cfg(unix)]
#[test]
fn a_build_that_prints_bytes_that_are_not_utf8_is_judged_by_its_exit() {
    let scratch = Scratch::new("bytes");
    let helper = helper(&scratch, "1.27.2");
    let home = scratch.0.join("home");
    let go = fake_go(
        &scratch,
        "go1.27.2",
        "printf 'go: /srv/caf\\351/out\\n' >&2; exit 1",
    );
    let mut events = Events::default();
    assert_eq!(
        build::build_tool(&go, &helper, &home, &quick(), &mut events),
        Err(NoHelper::Refused)
    );
    assert_eq!(
        events.0[0].fields,
        vec![("stderr", Field::Text("go: /srv/caf\\xe9/out".into()))]
    );
    assert!(home
        .join("go_gotypes-1.27.2")
        .join(build::BUILD_FAILED_MARKER)
        .is_file());
    let other = scratch.0.join("other-home");
    let go = fake_go(
        &scratch,
        "go1.27.2",
        "printf '\\351' >&2; echo built > \"$out\"; exit 0",
    );
    let mut events = Events::default();
    assert!(build::build_tool(&go, &helper, &other, &quick(), &mut events).is_ok());
    assert!(events.0.is_empty());
}

#[cfg(unix)]
#[test]
fn a_cache_that_cannot_be_written_or_a_go_that_cannot_start_is_a_failed_build() {
    let scratch = Scratch::new("raised");
    let helper = helper(&scratch, "1.27.2");
    let home = scratch.0.join("home");
    fs::write(&home, "").unwrap();
    let go = fake_go(&scratch, "go1.27.2", "touch \"$out\"; exit 0");
    let mut events = Events::default();
    assert_eq!(
        build::build_tool(&go, &helper, &home, &quick(), &mut events),
        Err(NoHelper::Refused)
    );
    let cache = home.join("go_gotypes-1.27.2");
    // The lock makes the cache's folder, and cannot (#3794).
    assert_eq!(
        events.0,
        vec![events::Event {
            key: events::BUILD_LOCK_UNUSABLE,
            level: events::Level::Warning,
            fields: vec![(
                "error",
                Field::Text(format!("[Errno 20] Not a directory: '{}'", cache.display()))
            )],
        }]
    );
    let missing = scratch.0.join("missing-go");
    let home = scratch.0.join("writable");
    let mut events = Events::default();
    assert_eq!(
        build::build_tool(&missing, &helper, &home, &quick(), &mut events),
        Err(NoHelper::Refused)
    );
    assert_eq!(
        events.0[0].fields,
        vec![(
            "stderr",
            Field::Text(format!(
                "[Errno 2] No such file or directory: '{}'",
                missing.display()
            ))
        )]
    );
    // Neither is remembered: the next sync tries again.
    assert!(!home
        .join("go_gotypes-1.27.2")
        .join(build::BUILD_FAILED_MARKER)
        .exists());
}

#[test]
fn no_anchor_runs_nothing() {
    let request = super::Request {
        repo: Path::new("/nowhere"),
        modules: &[],
        go: Path::new("/nowhere/go"),
        helper: Path::new("/nowhere/helper"),
        cgr_home: Path::new("/nowhere/home"),
        ignored_dirs: &[],
        limits: Limits::default(),
    };
    let outcome = super::type_facts(&request);
    assert!(outcome.events.0.is_empty());
    assert_eq!(outcome.facts, payload::Facts::default());
}

// --- GOFLAGS (#3797, #3805, #3806) ----------------------------------------

/// The module file and the rest of `goflags`, as `_split_modfile` gives
/// them.
fn split(goflags: &str) -> (String, String) {
    let split = goflags::split_modfile(OsStr::new(goflags));
    (
        split.modfile.into_string().unwrap(),
        split.rest.into_string().unwrap(),
    )
}

fn split_into(modfile: &str, rest: &str) -> (String, String) {
    (modfile.to_owned(), rest.to_owned())
}

/// The GOFLAGS the helper is built with, as `_build_goflags` gives it.
fn built(goflags: &str) -> String {
    goflags::build_goflags(OsStr::new(goflags))
        .into_string()
        .unwrap()
}

/// The GOFLAGS a run is handed for `goflags`, `None` for unset.
fn run_goflags(goflags: Option<&str>) -> Option<String> {
    let mut env = Env::default();
    if let Some(goflags) = goflags {
        env.set(GOFLAGS, goflags);
    }
    goflags::without_modfile(&mut env, Path::new("."));
    env.get(GOFLAGS)
        .map(|value| value.to_str().unwrap().to_owned())
}

#[test]
fn a_quoted_field_is_one_flag_blanks_and_all() {
    assert_eq!(
        split("-tags=x '-modfile=alt b.mod' -mod=mod"),
        split_into("alt b.mod", "-tags=x -mod=mod")
    );
    assert_eq!(
        split("-tags=x\t\"-modfile=alt b.mod\""),
        split_into("alt b.mod", "-tags=x")
    );
    // The field ends at its closing quote, and what follows is another.
    assert_eq!(split("'-modfile=a'b"), split_into("a", "b"));
    // A quote no same quote closes opens a field that runs to the next
    // blank, here one named `'-modfile`.
    assert_eq!(split("'-modfile=a b"), split_into("", "'-modfile=a b"));
    assert_eq!(split("\"-modfile=a' b"), split_into("", "\"-modfile=a' b"));
}

#[test]
fn both_spellings_are_cut_and_the_last_modfile_wins() {
    assert_eq!(
        split("-mod=mod --modfile=alt.mod"),
        split_into("alt.mod", "-mod=mod")
    );
    assert_eq!(
        split("-modfile=other.mod -modfile=/abs/alt.mod"),
        split_into("/abs/alt.mod", "")
    );
    // Each field goes with the blanks before it; the blanks after stay.
    assert_eq!(
        split("--modfile=a.mod -mod=mod -modfile=b.mod"),
        split_into("b.mod", " -mod=mod")
    );
    assert_eq!(
        split("-modfile=alt.mod -mod=mod"),
        split_into("alt.mod", " -mod=mod")
    );
    // A flag given no value, or of another name, is not a -modfile.
    assert_eq!(split("-modfile"), split_into("", "-modfile"));
    assert_eq!(split("-modfiles=x.mod"), split_into("", "-modfiles=x.mod"));
    assert_eq!(
        split("---modfile=x.mod"),
        split_into("", "---modfile=x.mod")
    );
}

#[test]
fn an_empty_modfile_names_go_mod() {
    assert_eq!(split("-modfile=alt.mod -modfile="), split_into("", ""));
    assert_eq!(split("-modfile="), split_into("", ""));
    assert_eq!(split("-modfile=a=b.mod"), split_into("a=b.mod", ""));
}

#[test]
fn the_build_keeps_each_modcacherw_as_written_and_nothing_else() {
    assert_eq!(built("-mod=vendor -modcacherw"), "-modcacherw");
    assert_eq!(
        built("--modcacherw '-modfile=alt b.mod' -mod=mod"),
        "--modcacherw"
    );
    assert_eq!(
        built("'-modcacherw=false'\t-modfile=alt.mod"),
        "'-modcacherw=false'"
    );
    assert_eq!(
        built("-modcacherw\t\t--modcacherw=true"),
        "-modcacherw --modcacherw=true"
    );
    assert_eq!(built("-mod=vendor -tags=x"), goflags::NO_GOFLAGS);
    assert_eq!(built("-modfile=alt.mod"), goflags::NO_GOFLAGS);
    assert_eq!(built("   "), goflags::NO_GOFLAGS);
}

#[test]
fn a_run_keeps_the_rest_and_a_lone_modfile_leaves_one_blank() {
    assert_eq!(
        run_goflags(Some("-modfile=alt.mod")).as_deref(),
        Some(goflags::NO_GOFLAGS)
    );
    assert_eq!(
        run_goflags(Some("-mod=mod -modfile=alt.mod")).as_deref(),
        Some("-mod=mod")
    );
    // Blanks left after the cut are a GOFLAGS of their own.
    assert_eq!(
        run_goflags(Some("  -modfile=alt.mod  ")).as_deref(),
        Some("  ")
    );
    // Without a -modfile GOFLAGS is left as it was, an empty one too.
    assert_eq!(run_goflags(Some("-mod=mod")).as_deref(), Some("-mod=mod"));
    assert_eq!(run_goflags(Some("-modfile")).as_deref(), Some("-modfile"));
    assert_eq!(run_goflags(Some("")).as_deref(), Some(""));
}

#[test]
fn an_unset_goflags_stays_unset_and_names_go_mod() {
    assert_eq!(run_goflags(None), None);
    assert_eq!(split(""), split_into("", ""));
    assert_eq!(built(""), goflags::NO_GOFLAGS);
}

#[cfg(unix)]
#[test]
fn every_byte_outside_a_cut_field_is_kept() {
    use std::os::unix::ffi::OsStrExt;
    let split = goflags::split_modfile(OsStr::from_bytes(b"-tags=caf\xe9 -modfile=b\xffd.mod"));
    assert_eq!(split.rest.as_bytes(), b"-tags=caf\xe9");
    assert_eq!(split.modfile.as_bytes(), b"b\xffd.mod");
}

#[test]
fn the_go_settings_digest_is_pythons() {
    // hashlib.sha256("GOA=x\0GOTOOLCHAIN=local\0".encode()).hexdigest():
    // only the GO variables, sorted by name, an empty one left out (#3815).
    let mut env = Env::default();
    env.set("GOTOOLCHAIN", "local");
    env.set("CGO_ENABLED", "0");
    env.set("NOT_GO", "1");
    env.set("GOA", "x");
    env.set("GOEMPTY", "");
    assert_eq!(
        build::go_settings(&env, Path::new("/nowhere")),
        "f1edfcce394c70237c8294817c021265456df6bb472947c397408b119b3710bf"
    );
}

#[cfg(unix)]
#[test]
fn a_go_setting_that_is_not_utf8_is_digested_as_python_encodes_it() {
    // As os.environ holds it, "caf\udce9", encoded with backslashreplace.
    use std::os::unix::ffi::OsStrExt;
    let mut env = Env::default();
    env.set("GOTOOLCHAIN", "local");
    env.set("GOA", "x");
    env.set("GOB", OsStr::from_bytes(b"caf\xe9.example.com"));
    assert_eq!(
        build::go_settings(&env, Path::new("/nowhere")),
        "63a451b410a558331ef55fb1edf5abf77db49a9a7025a6bfa6f9030ba913a4cf"
    );
}

#[cfg(unix)]
#[test]
fn a_go_setting_kept_in_the_settings_file_is_digested_under_the_environments() {
    // `go_settings(folder, env, prefix="GO")`: the file's non-empty GO
    // settings, read as lossy UTF-8, the environment's winning where it
    // gives one (#3815, #3817). The file's GOA is the environment's, and
    // its GOB=caf\xe9 reads "caf\ufffd"; with GOENV in the digest too:
    // hashlib.sha256("GOA=x\0GOB=caf\ufffd\0GOENV=<file>\0GOTOOLCHAIN=local\0"
    // .encode()).hexdigest().
    let scratch = Scratch::new("digest-kept");
    let file = scratch.0.join("env");
    fs::write(&file, b"GOA=y\nGOB=caf\xe9\nGOC=\nNOT_GO=1\ngoflags=z\n").unwrap();
    let mut env = Env::default();
    env.set("GOTOOLCHAIN", "local");
    env.set("GOA", "x");
    env.set("GOENV", file.as_os_str());
    let mut text = String::new();
    for (name, value) in [
        ("GOA", "x"),
        ("GOB", "caf\u{fffd}"),
        ("GOENV", file.to_str().unwrap()),
        ("GOTOOLCHAIN", "local"),
    ] {
        text.push_str(&format!("{name}={value}\0"));
    }
    use sha2::Digest;
    let expected = crate::trees::hex(&sha2::Sha256::digest(text.as_bytes()));
    assert_eq!(build::go_settings(&env, &scratch.0), expected);
    // An empty variable takes the file's value, as Go takes it.
    env.set("GOA", "");
    assert_ne!(build::go_settings(&env, &scratch.0), expected);
}

#[cfg(unix)]
#[test]
fn a_build_that_leaves_no_fresh_helper_is_warned_of_once() {
    // It exits 0 having written nothing, or a helper older than its
    // sources; neither the build nor the lock has said why (#3800).
    for build in [
        "exit 0",
        "echo built > \"$out\"; touch -t 197001020000 \"$out\"; exit 0",
    ] {
        let scratch = Scratch::new("stale");
        let helper = helper(&scratch, "1.27.2");
        let home = scratch.0.join("home");
        let go = fake_go(&scratch, "go1.27.2", build);
        let mut events = Events::default();
        assert_eq!(
            build::build_tool(&go, &helper, &home, &quick(), &mut events),
            Err(NoHelper::Refused)
        );
        let binary = home.join("go_gotypes-1.27.2/out").join(build::BINARY_NAME);
        assert_eq!(events.keys(), vec![events::BUILD_ARTIFACT_STALE], "{build}");
        assert_eq!(events.0[0].fields, vec![("artifact", Field::Path(binary))]);
        assert!(!home
            .join("go_gotypes-1.27.2")
            .join(build::BUILD_FAILED_MARKER)
            .exists());
    }
}

// --- Go's settings file (#3804, #3807) ------------------------------------

/// The `go` on `PATH`, where there is one.
#[cfg(unix)]
fn go_on_path() -> Option<PathBuf> {
    let paths = std::env::var_os("PATH")?;
    std::env::split_paths(&paths)
        .map(|folder| folder.join("go"))
        .find(|go| go.is_file())
}

/// `vars`, each `{root}` in a value spelled as `root`, and nothing else:
/// never this process's own settings or the user's settings file.
fn settings_env(root: &Path, vars: &[(&str, &str)]) -> Env {
    let mut env = Env::default();
    for (name, value) in vars {
        env.set(name, value.replace("{root}", root.to_str().unwrap()));
    }
    env
}

#[cfg(unix)]
fn write(path: &Path, text: &str) {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, text).unwrap();
}

/// What the reader gives for `name` in `folder` under `env`, on the Unix
/// rules, and, where Go is installed, what `go env <name>` itself prints
/// there, which must be the same.
#[cfg(unix)]
fn read_alike(name: &str, folder: &Path, env: &Env) -> String {
    use super::go_env::{setting_on, Platform};
    let read = setting_on(Platform::Unix, name, folder, env)
        .into_string()
        .unwrap();
    if let (Some(go), Platform::Unix) = (go_on_path(), super::go_env::HOST) {
        let mut go_env = env.clone();
        go_env.set("GOTOOLCHAIN", "local");
        let args = ["env", name].map(std::ffi::OsString::from);
        let printed =
            match super::process::run(&go, &args, Some(folder), &go_env, Duration::from_secs(60)) {
                super::process::Finished::Exited {
                    code: 0, stdout, ..
                } => String::from_utf8(stdout).unwrap(),
                other => panic!("go env {name} failed: {other:?}"),
            };
        assert_eq!(printed.strip_suffix('\n'), Some(read.as_str()), "{env:?}");
    }
    read
}

/// A settings file at every place a case can name, each holding GOFLAGS
/// set to its own path from `root` (`_place_every_candidate`), and a
/// folder where `dir`'s would be. `home/link` leads to `other/inner`, so
/// `home/link/..` is `home` as Go cleans a path and `other` as the system
/// resolves it.
#[cfg(unix)]
fn place_every_candidate(root: &Path) {
    for rel in [
        "named",
        "run/named",
        "home/.config/go/env",
        "xdg/go/env",
        "other/.config/go/env",
    ] {
        write(&root.join(rel), &format!("GOFLAGS={rel}\n"));
    }
    fs::create_dir_all(root.join("other/inner")).unwrap();
    fs::create_dir_all(root.join("dir/go/env")).unwrap();
    std::os::unix::fs::symlink(root.join("other/inner"), root.join("home/link")).unwrap();
}

/// Where the file is on Linux and the other Unix systems: the variables
/// and the file's path from the scratch folder, or empty where Go reads
/// none, for a `go` run in `run`.
#[cfg(unix)]
const UNIX_LOCATIONS: &[(&[(&str, &str)], &str)] = &[
    (&[("GOENV", "{root}/named")], "named"),
    // A relative GOENV, opened from the folder Go runs in.
    (&[("GOENV", "named"), ("HOME", "{root}/home")], "run/named"),
    (&[("GOENV", "off"), ("HOME", "{root}/home")], ""),
    (
        &[("GOENV", ""), ("HOME", "{root}/home")],
        "home/.config/go/env",
    ),
    // $XDG_CONFIG_HOME when it is absolute, none when it is relative, and
    // $HOME/.config when it is empty.
    (
        &[("XDG_CONFIG_HOME", "{root}/xdg"), ("HOME", "{root}/home")],
        "xdg/go/env",
    ),
    (&[("XDG_CONFIG_HOME", "xdg"), ("HOME", "{root}/home")], ""),
    (
        &[("XDG_CONFIG_HOME", ""), ("HOME", "{root}/home")],
        "home/.config/go/env",
    ),
    (&[("HOME", "{root}/home/link/..")], "home/.config/go/env"),
    // A folder at the path holds no setting.
    (
        &[("XDG_CONFIG_HOME", "{root}/dir"), ("HOME", "{root}/home")],
        "",
    ),
    (&[("GOENV", "{root}/dir/go/env")], ""),
    (&[("HOME", "")], ""),
    (&[], ""),
];

#[cfg(unix)]
#[test]
fn the_settings_file_is_where_go_looks_for_it() {
    let scratch = Scratch::new("goenv-where");
    place_every_candidate(&scratch.0);
    let run = scratch.0.join("run");
    for (vars, found) in UNIX_LOCATIONS {
        let env = settings_env(&scratch.0, vars);
        assert_eq!(read_alike(GOFLAGS, &run, &env), *found, "{vars:?}");
    }
}

#[test]
fn the_settings_file_is_where_go_looks_for_it_elsewhere() {
    // macOS and iOS look in $HOME/Library/Application Support and never in
    // $XDG_CONFIG_HOME, and Windows in %AppData%.
    use super::go_env::{settings_file, Platform};
    let root = Path::new("/r");
    type Case<'a> = (Platform, &'a [(&'a str, &'a str)], Option<&'a str>);
    let cases: &[Case<'_>] = &[
        (
            Platform::Apple,
            &[("HOME", "/r/home")],
            Some("/r/home/Library/Application Support/go/env"),
        ),
        (
            Platform::Apple,
            &[("HOME", "/r/home"), ("XDG_CONFIG_HOME", "/r/xdg")],
            Some("/r/home/Library/Application Support/go/env"),
        ),
        (Platform::Apple, &[("XDG_CONFIG_HOME", "/r/xdg")], None),
        (
            Platform::Windows,
            &[("APPDATA", "/r/appdata"), ("HOME", "/r/home")],
            Some("/r/appdata/go/env"),
        ),
        (
            Platform::Windows,
            &[("HOME", "/r/home"), ("XDG_CONFIG_HOME", "/r/xdg")],
            None,
        ),
        (
            Platform::Windows,
            &[("APPDATA", ""), ("GOENV", "/r/named")],
            Some("/r/named"),
        ),
    ];
    for (platform, vars, found) in cases {
        let env = settings_env(root, vars);
        assert_eq!(
            settings_file(*platform, root, &env),
            found.map(|found| Path::new(found).components().collect::<PathBuf>()),
            "{platform:?} {vars:?}"
        );
    }
}

/// What a settings file holds, and the GOFLAGS Go reads from it.
#[cfg(unix)]
const FILE_LINES: &[(&str, &str)] = &[
    ("GOFLAGS=-mod=mod\n", "-mod=mod"),
    (
        "GOFLAGS=-tags=a  '-modfile=alt b.mod' ",
        "-tags=a  '-modfile=alt b.mod' ",
    ),
    // A later line wins, an empty one too.
    (
        "GOFLAGS=-mod=mod\nGOFLAGS=-modfile=alt.mod\n",
        "-modfile=alt.mod",
    ),
    ("GOFLAGS=-mod=mod\nGOFLAGS=\n", ""),
    // A line that does not start with a capital, or has no `=`, is skipped.
    (
        "# GOFLAGS=-mod=mod\ngoflags=-mod=mod\n GOFLAGS=y\nGOFLAGS\n\n",
        "",
    ),
    ("goflags=-mod=mod\nGOFLAGS=-tags=x\n", "-tags=x"),
    // A CRLF line keeps its `\r`.
    (
        "GOPROXY=off\nGOFLAGS=-mod=vendor\r\nGOSUMDB=off",
        "-mod=vendor\r",
    ),
    ("GOFLAGS==x=y", "=x=y"),
];

#[cfg(unix)]
#[test]
fn a_line_of_the_settings_file_reads_as_go_reads_it() {
    let scratch = Scratch::new("goenv-lines");
    let file = scratch.0.join("env");
    let env = settings_env(&scratch.0, &[("GOENV", "{root}/env")]);
    for (text, found) in FILE_LINES {
        write(&file, text);
        assert_eq!(read_alike(GOFLAGS, &scratch.0, &env), *found, "{text:?}");
    }
    assert_eq!(super::go_env::file_value(b"", GOFLAGS), None);
    assert_eq!(
        super::go_env::file_value(b"GOWORK=a\nGOFLAGS=b", "GOWORK"),
        Some(&b"a"[..])
    );
}

#[cfg(unix)]
#[test]
fn the_environment_wins_unless_it_leaves_the_setting_empty() {
    let scratch = Scratch::new("goenv-env");
    write(&scratch.0.join("env"), "GOFLAGS=-mod=mod\n");
    for (given, found) in [
        (None, "-mod=mod"),
        (Some(""), "-mod=mod"),
        (Some("-tags=x"), "-tags=x"),
    ] {
        let mut env = settings_env(&scratch.0, &[("GOENV", "{root}/env")]);
        if let Some(given) = given {
            env.set(GOFLAGS, given);
        }
        assert_eq!(read_alike(GOFLAGS, &scratch.0, &env), found, "{given:?}");
    }
}

#[cfg(unix)]
#[test]
fn a_kept_gowork_reads_as_go_env_gowork_names_it() {
    let scratch = Scratch::new("goenv-gowork");
    let workfile = scratch.0.join("kept.work");
    write(&workfile, "go 1.21\n");
    write(
        &scratch.0.join("env"),
        &format!("GOWORK={}\n", workfile.display()),
    );
    let mut env = settings_env(&scratch.0, &[("GOENV", "{root}/env")]);
    assert_eq!(
        read_alike("GOWORK", &scratch.0, &env),
        workfile.to_str().unwrap()
    );
    env.set("GOWORK", "");
    assert_eq!(
        read_alike("GOWORK", &scratch.0, &env),
        workfile.to_str().unwrap()
    );
    env.set("GOWORK", "off");
    assert_eq!(read_alike("GOWORK", &scratch.0, &env), "off");
}

#[cfg(unix)]
#[test]
fn a_pipe_for_a_settings_file_is_never_opened() {
    // Opening a pipe blocks until something writes to it.
    let scratch = Scratch::new("goenv-pipe");
    mkfifo(&scratch.0.join("env"));
    let env = settings_env(&scratch.0, &[("GOENV", "{root}/env")]);
    assert_eq!(super::go_env::go_setting(GOFLAGS, &scratch.0, &env), "");
}

#[cfg(unix)]
#[test]
fn a_kept_value_that_is_not_utf8_reads_as_lossy_utf8() {
    // `bytes.decode("utf-8", "replace")`, as Python reads the file on
    // every system (#3817), so a -modfile kept so is the same path.
    let scratch = Scratch::new("goenv-bytes");
    fs::write(
        scratch.0.join("env"),
        b"GOFLAGS=-tags=caf\xe9 -modfile=b\xf0\x80d.mod\n",
    )
    .unwrap();
    let env = settings_env(&scratch.0, &[("GOENV", "{root}/env")]);
    assert_eq!(
        super::go_env::go_setting(GOFLAGS, &scratch.0, &env),
        "-tags=caf\u{fffd} -modfile=b\u{fffd}\u{fffd}d.mod"
    );
    assert_eq!(
        super::go_env::file_settings(b"GOA=1\nGO\xffB=2\nGO\xef\xbf\xbdB=3\n")
            .into_iter()
            .collect::<Vec<_>>(),
        vec![
            ("GOA".to_owned(), "1".to_owned()),
            ("GO\u{fffd}B".to_owned(), "3".to_owned()),
        ]
    );
}

#[cfg(unix)]
#[test]
fn a_run_cuts_a_kept_modfile_read_in_its_modules_folder() {
    // A kept -modfile is cut out and the rest set over the file's, a lone
    // one as a blank; a kept GOFLAGS without one is left for Go to read.
    // A relative GOENV opens from the module's folder, so another folder
    // reads no file.
    let scratch = Scratch::new("goenv-users");
    let module = scratch.0.join("m");
    write(
        &module.join("kept.env"),
        "GOFLAGS=-tags=x -modfile=alt.mod\n",
    );
    let mut env = settings_env(&scratch.0, &[("GOENV", "kept.env")]);
    goflags::without_modfile(&mut env, &module);
    assert_eq!(env.get(GOFLAGS), Some(OsStr::new("-tags=x")));
    let mut elsewhere = settings_env(&scratch.0, &[("GOENV", "kept.env")]);
    goflags::without_modfile(&mut elsewhere, &scratch.0);
    assert_eq!(elsewhere.get(GOFLAGS), None);
    write(&module.join("kept.env"), "GOFLAGS=-modfile=alt.mod\n");
    let mut lone = settings_env(&scratch.0, &[("GOENV", "kept.env")]);
    goflags::without_modfile(&mut lone, &module);
    assert_eq!(lone.get(GOFLAGS), Some(OsStr::new(goflags::NO_GOFLAGS)));
    write(&module.join("kept.env"), "GOFLAGS=-mod=mod\n");
    let mut kept = settings_env(&scratch.0, &[("GOENV", "kept.env")]);
    goflags::without_modfile(&mut kept, &module);
    assert_eq!(kept.get(GOFLAGS), None);
}

#[test]
fn the_cache_and_the_overlay_folder_are_absolute_whatever_home_and_tmpdir_say() {
    // `go build` runs in the cache's `src` folder and the helper hands the
    // overlay to `go` in each anchor's folder: a relative path would name a
    // file there instead (#3943 review).
    let cache = build::cache_dir(Path::new("relative-home"), Path::new("no-helper-here"));
    assert!(cache.is_absolute());
    assert!(cache.ends_with(Path::new("relative-home").join(cache.file_name().unwrap())));
    let base = overlay::absolute_or_as_is(PathBuf::from("relative-tmp"));
    assert!(base.is_absolute());
    assert!(base.ends_with("relative-tmp"));
    let already = std::env::temp_dir();
    assert_eq!(
        overlay::absolute_or_as_is(already.clone()),
        std::path::absolute(&already).unwrap()
    );
}

#[test]
fn a_folder_that_takes_no_overlay_says_why() {
    // The caller then tries the next folder, and runs no load when none
    // takes it (#3943 review).
    let scratch = Scratch::new("gotypes-overlay-base");
    let not_a_folder = scratch.0.join("file");
    fs::write(&not_a_folder, "").unwrap();
    let paths = [PathBuf::from("/r/zz.go")];

    assert!(!overlay::overlay_in(&not_a_folder, &paths)
        .err()
        .unwrap()
        .is_empty());
    let written = overlay::overlay_in(&scratch.0, &paths).unwrap();
    assert!(written.file.starts_with(&scratch.0));
}

#[test]
fn an_anchor_under_a_dot_root_keeps_its_path() {
    // pathlib drops `.` parts: `sub` relative to `.` is `sub`, not the root.
    assert_eq!(
        posix_relative(Path::new("."), Path::new("sub")).as_deref(),
        Some("sub")
    );
    assert_eq!(
        posix_relative(Path::new("."), Path::new("./sub/deep")).as_deref(),
        Some("sub/deep")
    );
    assert_eq!(
        posix_relative(Path::new("."), Path::new(".")).as_deref(),
        Some("")
    );
    assert_eq!(
        posix_relative(Path::new("/r"), Path::new("/r/sub")).as_deref(),
        Some("sub")
    );
    assert_eq!(posix_relative(Path::new("/r"), Path::new("/s")), None);
}

#[cfg(target_os = "linux")]
#[test]
fn spawning_a_script_retries_transient_etxtbsy_and_gives_up_when_held() {
    use std::os::unix::fs::PermissionsExt;
    let scratch = Scratch::new("etxtbsy");
    let script = scratch.0.join("probe.sh");
    fs::write(&script, "#!/bin/sh\necho ok\n").unwrap();
    fs::set_permissions(&script, fs::Permissions::from_mode(0o755)).unwrap();

    // A writable descriptor held briefly (as a sibling thread's forked
    // child holds one between fork and exec) clears before the retry
    // budget runs out, so `process::run` still succeeds.
    let held = fs::OpenOptions::new().write(true).open(&script).unwrap();
    let releaser = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(25));
        drop(held);
    });
    let result = super::process::run(
        &script,
        &[],
        None,
        &Env::inherited(),
        Duration::from_secs(5),
    );
    releaser.join().unwrap();
    match result {
        super::process::Finished::Exited { code, stdout, .. } => {
            assert_eq!(code, 0);
            assert_eq!(stdout, b"ok\n");
        }
        other => panic!("expected retry past transient ETXTBSY, got {other:?}"),
    }

    // A descriptor held past the deadline stops retrying and reports ETXTBSY.
    let _still_open = fs::OpenOptions::new().write(true).open(&script).unwrap();
    match super::process::run(
        &script,
        &[],
        None,
        &Env::inherited(),
        Duration::from_millis(60),
    ) {
        super::process::Finished::NotStarted(error) => {
            assert_eq!(error.raw_os_error(), Some(libc::ETXTBSY));
        }
        other => panic!("expected ETXTBSY while writable fd stays open, got {other:?}"),
    }
}

#[cfg(unix)]
#[test]
fn a_file_that_is_no_program_does_not_start_on_any_system() {
    use std::os::unix::fs::PermissionsExt;
    let scratch = Scratch::new("no-program");
    let broken = scratch.0.join("go");
    fs::write(&broken, b"\x00\x01 not a program\n").unwrap();
    fs::set_permissions(&broken, fs::Permissions::from_mode(0o755)).unwrap();

    match super::process::run(
        &broken,
        &[],
        None,
        &Env::inherited(),
        Duration::from_secs(5),
    ) {
        super::process::Finished::NotStarted(error) => {
            assert_eq!(error.raw_os_error(), Some(libc::ENOEXEC));
        }
        other => panic!("expected ENOEXEC, got {other:?}"),
    }
}

#[cfg(unix)]
#[test]
fn what_macos_runs_is_a_script_or_a_mach_o_file() {
    let scratch = Scratch::new("program-heads");
    let file = scratch.0.join("file");
    let refused = |head: &[u8]| {
        fs::write(&file, head).unwrap();
        super::process::refuse_no_program(&file)
            .err()
            .and_then(|error| error.raw_os_error())
    };

    for head in [
        &b"#!/bin/sh\n"[..],
        b"\xcf\xfa\xed\xfe\x07\x00\x00\x01",
        b"\xce\xfa\xed\xfe",
        b"\xca\xfe\xba\xbe",
        b"\xca\xfe\xba\xbf",
    ] {
        assert_eq!(refused(head), None, "{head:?}");
    }
    for head in [&b"echo ok\n"[..], b"", b"#", b"\xcf\xfa\xed", b"\x7fELF"] {
        assert_eq!(refused(head), Some(libc::ENOEXEC), "{head:?}");
    }
    // One that is not there is the kernel's to refuse.
    assert!(super::process::refuse_no_program(&scratch.0.join("none")).is_ok());
}
