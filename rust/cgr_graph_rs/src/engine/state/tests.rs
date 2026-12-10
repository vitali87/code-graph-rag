//! The state files and change detection on small cases.
//! `codebase_rag/tests/test_engine_change_detection.py` holds them to
//! Python's own readers, writers and sync, byte for byte.

use std::collections::{BTreeSet, HashSet};
use std::fs;
use std::path::Path;

use super::super::ignore::IgnoreRules;
use super::super::tests::Scratch;
use super::super::{md5_file, Engine};
use super::json::{self, object_members, Value};
use super::*;

fn members(text: &str) -> Vec<(Option<String>, Value)> {
    object_members(text).unwrap().unwrap()
}

fn refused(text: &str) -> bool {
    object_members(text).is_err()
}

#[test]
fn json_accepts_what_python_accepts() {
    assert_eq!(object_members(" [1, {\"a\": [[]]}] \n").unwrap(), None);
    assert_eq!(
        members("{\"a\": NaN, \"b\": -Infinity, \"c\": 1e400, \"d\": -0}")
            .into_iter()
            .map(|(_, value)| format!("{value:?}"))
            .collect::<Vec<_>>(),
        ["Float(NaN)", "Float(-inf)", "Float(inf)", "Int(Some(0.0))"]
    );
    // Duplicates are kept in order; the reader folds them as a dict does.
    assert_eq!(members("{\"a\": 1, \"a\": 2}").len(), 2);
    assert_eq!(
        members(r#"{"\ud83d\ude00\u00e9\/\n": "x\"y"}"#),
        [(
            Some("\u{1f600}\u{e9}/\n".to_owned()),
            Value::Str(Some("x\"y".to_owned()))
        )]
    );
}

#[test]
fn json_refuses_what_python_refuses() {
    for text in [
        "",
        "\u{feff}{}",
        "{} x",
        "{\"a\": 1,}",
        "[1,]",
        "{\"a\" 1}",
        "{'a': 1}",
        "{\"a\": 01}",
        "{\"a\": 1.}",
        "{\"a\": -}",
        "{\"a\": \"\t\"}",
        "{\"a\": \"\\x\"}",
        "{\"a\": \"\\u12g4\"}",
        "{\"a\": \"\\ud800\\u12g4\"}",
        "{\"a\": \"unterminated}",
        "{\"a\": nul}",
    ] {
        assert!(refused(text), "{text:?} should be refused");
    }
    let digits = "1".repeat(json::INT_MAX_STR_DIGITS + 1);
    assert!(refused(&format!("{{\"a\": [{digits}]}}")));
    assert!(!refused(&format!("{{\"a\": {}}}", &digits[1..])));
    // A float has no digit limit.
    assert!(!refused(&format!("{{\"a\": {digits}.0}}")));
}

#[test]
fn json_numbers_end_where_python_s_do() {
    // `1e` and `1.` are a number and then a stray character.
    assert!(refused("[1e]"));
    assert!(refused("[1.]"));
    assert_eq!(members("{\"a\": 1E+2}")[0].1, Value::Float(100.0));
    assert_eq!(
        members(&format!("{{\"a\": 1{}}}", "0".repeat(400)))[0].1,
        Value::Int(None)
    );
}

#[test]
fn json_keeps_a_lone_surrogate_out_of_rust_strings() {
    let found = members(r#"{"a\udcff": "x", "b": "\ud800", "c": "\ud800\u0041"}"#);
    assert_eq!(found[0].0, None);
    assert_eq!(found[1].1, Value::Str(None));
    assert_eq!(found[2].1, Value::Str(None));
}

#[test]
fn json_nesting_stops_where_python_s_does_and_never_exhausts_the_stack() {
    let nested = |depth: usize| format!("{{\"a\": {}{}}}", "[".repeat(depth), "]".repeat(depth));
    // The object is the first of the levels.
    assert_eq!(members(&nested(json::MAX_NESTING - 1))[0].1, Value::Other);
    assert!(refused(&nested(json::MAX_NESTING)));
    assert!(refused(&nested(1_000_000)));
    let top = |depth: usize| format!("{}{}", "[".repeat(depth), "]".repeat(depth));
    assert_eq!(object_members(&top(json::MAX_NESTING)).unwrap(), None);
    assert!(refused(&top(json::MAX_NESTING + 1)));
}

#[test]
fn a_whole_document_decodes_as_json_loads_decodes_it() {
    use json::{document, Node};
    let found = document(r#" {"a": [1, -0, 2.5, true, null, "x", {}], "a": {"b": []}} "#);
    let Ok(Node::Object(members)) = found else {
        panic!("{found:?}");
    };
    assert_eq!(members.len(), 2);
    assert_eq!(
        members[0].1,
        Node::Array(vec![
            Node::Int("1".into()),
            Node::Int("-0".into()),
            Node::Float(2.5),
            Node::Bool(true),
            Node::Null,
            Node::Str(Some("x".into())),
            Node::Object(Vec::new()),
        ])
    );
    assert_eq!(
        members[1].1,
        Node::Object(vec![(Some("b".into()), Node::Array(Vec::new()))])
    );
    // An int is kept as its digits, past what a float holds exactly.
    assert_eq!(
        document("9007199254740993").unwrap(),
        Node::Int("9007199254740993".into())
    );
    for refused in [
        "",
        "[1,]",
        "{\"a\" 1}",
        "[1] [2]",
        "\u{feff}[]",
        "[\"\t\"]",
        "{\"a\": }",
    ] {
        assert!(document(refused).is_err(), "{refused:?}");
    }
    let digits = "1".repeat(json::INT_MAX_STR_DIGITS + 1);
    assert!(document(&digits).is_err());
    let top = |depth: usize| format!("{}{}", "[".repeat(depth), "]".repeat(depth));
    assert!(document(&top(json::MAX_NESTING)).is_ok());
    assert!(document(&top(json::MAX_NESTING + 1)).is_err());
    assert!(document(&top(1_000_000)).is_err());
}

#[test]
fn floats_are_written_as_repr_writes_them() {
    for (value, repr) in [
        (0.0, "0.0"),
        (-0.0, "-0.0"),
        (1.0, "1.0"),
        (1.5, "1.5"),
        (0.1, "0.1"),
        (1795611622.6097696, "1795611622.6097696"),
        (1e15, "1000000000000000.0"),
        (1e16, "1e+16"),
        (1.5e16, "1.5e+16"),
        (0.0001, "0.0001"),
        (0.00001, "1e-05"),
        (5e-324, "5e-324"),
        (1.7976931348623157e308, "1.7976931348623157e+308"),
        (123456789.12345679, "123456789.12345679"),
        // Exactly halfway between two shortest strings: `repr` rounds to
        // even, where `{:e}` alone rounds up.
        (26_363_981_746_409.0 + 0.3125, "26363981746409.312"),
        (1_059_438_285_926_254.0 + 0.25, "1059438285926254.2"),
    ] {
        assert_eq!(json::float_repr(value), repr);
    }
    assert_eq!(json::json_float(f64::NAN), "NaN");
    assert_eq!(json::json_float(f64::NEG_INFINITY), "-Infinity");
}

#[test]
fn the_files_are_laid_out_as_json_dump_lays_them_out() {
    let hashes: Entries<String> = [("a.py", "x"), ("é", "unreadable")]
        .into_iter()
        .map(|(k, v)| (k.to_owned(), v.to_owned()))
        .collect();
    assert_eq!(
        hash_cache_text(&hashes),
        "{\n  \"a.py\": \"x\",\n  \"\\u00e9\": \"unreadable\"\n}"
    );
    assert_eq!(hash_cache_text(&Entries::new()), "{}");
    let mtimes: Entries<f64> = [(".", 1.5), ("src", 2.0)]
        .into_iter()
        .map(|(k, v)| (k.to_owned(), v))
        .collect();
    assert_eq!(dir_mtimes_text(&mtimes), "{\".\": 1.5, \"src\": 2.0}");
    assert_eq!(dir_mtimes_text(&Entries::new()), "{}");
}

#[test]
fn entries_keep_a_dict_s_order() {
    let mut entries: Entries<u8> = [("a", 1), ("b", 2), ("a", 3)]
        .into_iter()
        .map(|(k, v)| (k.to_owned(), v))
        .collect();
    assert_eq!(entries.iter().collect::<Vec<_>>(), [("a", &3), ("b", &2)]);
    entries.remove_all(&BTreeSet::from(["a".to_owned()]));
    entries.insert("a".to_owned(), 4);
    assert_eq!(entries.keys().collect::<Vec<_>>(), ["b", "a"]);
}

#[test]
fn the_readers_fold_and_filter_as_python_s_do() {
    let scratch = Scratch::new("state-readers");
    let cache = scratch.0.join("cache.json");
    fs::write(
        &cache,
        r#"{"a": 1, "b": "y", "a": "x", "c\udcff": "z", "d": "\udcff", "e": null}"#,
    )
    .unwrap();
    let read = read_hash_cache(&cache);
    assert_eq!(read.error, None);
    assert_eq!(
        read.entries.iter().collect::<Vec<_>>(),
        [
            ("a", &"x".to_owned()),
            ("b", &"y".to_owned()),
            ("d", &UNREADABLE.to_owned()),
            ("e", &UNREADABLE.to_owned()),
        ]
    );
    fs::write(&cache, b"\xff{}").unwrap();
    assert!(read_hash_cache(&cache).error.is_some());
    assert_eq!(
        read_hash_cache(&scratch.0.join("missing")),
        HashCacheRead::default()
    );

    let mtimes = scratch.0.join("mtimes.json");
    fs::write(
        &mtimes,
        r#"{".": 1, "a": true, "b": "x", "c\udcff": 2.5, "d": 2.5}"#,
    )
    .unwrap();
    assert_eq!(
        read_dir_mtimes(&mtimes).iter().collect::<Vec<_>>(),
        [(".", &1.0), ("a", &1.0), ("d", &2.5)]
    );
    fs::write(
        &mtimes,
        format!("{{\".\": 1, \"a\": 1{}}}", "0".repeat(400)),
    )
    .unwrap();
    assert!(read_dir_mtimes(&mtimes).is_empty());
}

#[test]
fn the_state_folder_is_named_as_python_names_it() {
    let scratch = Scratch::new("state-name");
    let digest = |path: &Path| {
        let resolved = resolve(path);
        super::super::hex(&Sha256::digest(resolved.to_str().unwrap().as_bytes()))[..8].to_owned()
    };
    let mut names = vec![
        ("plain", "plain"),
        ("a.b c", "a_b_c"),
        // A run of such characters is one `_`.
        ("a..b  é c", "a_b_c"),
        ("мой-repo", "repo"),
        ("__x--", "x"),
        ("-._", "repo"),
        ("é-é", "repo"),
    ];
    // Win32 strips a name's trailing dots, so `...` is its parent there.
    if cfg!(unix) {
        names.push(("...", "repo"));
    }
    for (name, base) in names {
        let dir = scratch.0.join(name);
        fs::create_dir_all(&dir).unwrap();
        assert_eq!(
            state_dir_name(&dir).unwrap(),
            format!("{base}__{}", digest(&dir)),
            "{name}"
        );
    }
    // A path that does not exist resolves as far as it does.
    let missing = scratch.0.join("gone").join("..").join("plain");
    assert_eq!(resolve(&missing), resolve(&scratch.0.join("plain")));
}

#[test]
fn a_first_use_moves_old_state_in_and_never_replaces_a_file() {
    let scratch = Scratch::new("state-adopt");
    let repo = scratch.0.join("repo");
    let home = scratch.0.join("home");
    fs::create_dir_all(&repo).unwrap();
    for name in [
        HASH_CACHE_FILENAME,
        DIR_MTIMES_FILENAME,
        ".cgr-sync-lock",
        EDIT_HISTORY_FILENAME,
    ] {
        fs::write(repo.join(name), name).unwrap();
    }
    let stamp = utime_instant(1_000_000_000.25).unwrap();
    let file = fs::OpenOptions::new()
        .write(true)
        .open(repo.join(HASH_CACHE_FILENAME))
        .unwrap();
    file.set_times(fs::FileTimes::new().set_modified(stamp))
        .unwrap();
    drop(file);
    let dir = state_dir(&home, &repo).unwrap();
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join(DIR_MTIMES_FILENAME), "kept").unwrap();

    let prepared = prepare_state_dir(&home, &repo).unwrap();

    assert_eq!(prepared.dir, dir);
    assert_eq!(prepared.adopted, [HASH_CACHE_FILENAME]);
    assert!(prepared.failed.is_empty());
    assert_eq!(
        fs::read_to_string(dir.join(DIR_MTIMES_FILENAME)).unwrap(),
        "kept"
    );
    let moved = dir.join(HASH_CACHE_FILENAME);
    assert_eq!(fs::read_to_string(&moved).unwrap(), HASH_CACHE_FILENAME);
    assert_eq!(fs::metadata(&moved).unwrap().modified().unwrap(), stamp);
    // The checkout's copies are gone, but for the lock and the history.
    let mut left: Vec<String> = fs::read_dir(&repo)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect();
    left.sort();
    assert_eq!(left, [".cgr-edit-history.json", ".cgr-sync-lock"]);
    // No temporary file is left beside the state.
    assert_eq!(fs::read_dir(&dir).unwrap().count(), 2);
}

#[test]
fn a_read_only_old_state_file_moves_in_as_python_moves_it() {
    // `shutil.copy2` sets the copy's times before its mode, so a read-only
    // file moves in with its bytes, times and mode (bot review).
    let scratch = Scratch::new("state-adopt-read-only");
    let repo = scratch.0.join("repo");
    let home = scratch.0.join("home");
    let legacy = repo.join(HASH_CACHE_FILENAME);
    write(&repo, HASH_CACHE_FILENAME, "{}");
    let stamp = utime_instant(1_000_000_000.25).unwrap();
    hold_mtime(&legacy, stamp);
    let mut read_only = fs::metadata(&legacy).unwrap().permissions();
    read_only.set_readonly(true);
    fs::set_permissions(&legacy, read_only.clone()).unwrap();

    let prepared = prepare_state_dir(&home, &repo).unwrap();

    assert!(prepared.failed.is_empty(), "{:?}", prepared.failed);
    assert_eq!(prepared.adopted, [HASH_CACHE_FILENAME]);
    let moved = prepared.dir.join(HASH_CACHE_FILENAME);
    assert_eq!(fs::read_to_string(&moved).unwrap(), "{}");
    let metadata = fs::metadata(&moved).unwrap();
    assert_eq!(metadata.modified().unwrap(), stamp);
    assert_eq!(metadata.permissions(), read_only);
    // Gone from the checkout, on POSIX: on Windows a read-only file can
    // refuse its removal, as it refuses Python's unlink there.
    if cfg!(unix) {
        assert!(!legacy.exists());
    }
}

#[test]
fn a_published_cache_carries_its_stamp_and_replaces_the_last() {
    let scratch = Scratch::new("state-publish");
    let path = scratch.0.join("state").join(HASH_CACHE_FILENAME);
    let hashes: Entries<String> = [("a.py".to_owned(), "x".to_owned())].into_iter().collect();
    let stamp = 1_795_611_622.609_769_6;

    publish_hash_cache(&path, &hashes, stamp).unwrap();
    publish_hash_cache(&path, &hashes, stamp).unwrap();

    assert_eq!(
        fs::read(&path).unwrap(),
        text_mode_bytes(&hash_cache_text(&hashes))
    );
    let modified = fs::metadata(&path).unwrap().modified().unwrap();
    assert_eq!(Some(modified), utime_instant(stamp));
    // Read back as Python reads it, the stamp is the same float.
    assert_eq!(python_mtime(&fs::metadata(&path).unwrap()), stamp);
    assert_eq!(fs::read_dir(path.parent().unwrap()).unwrap().count(), 1);
    // A cache whose folder is a file fails, leaving nothing behind.
    let blocked = scratch.0.join("file");
    fs::write(&blocked, "").unwrap();
    assert!(publish_hash_cache(&blocked.join(HASH_CACHE_FILENAME), &hashes, stamp).is_err());
}

#[test]
fn utime_rounds_nanoseconds_down_as_python_does() {
    let instant = |seconds: f64| {
        utime_instant(seconds)
            .unwrap()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
    };
    assert_eq!(instant(1.5).subsec_nanos(), 500_000_000);
    assert_eq!(instant(0.0).as_nanos(), 0);
    // 0.1 is a little over a tenth: floor keeps 100000000 ns.
    assert_eq!(instant(0.1).subsec_nanos(), 100_000_000);
    assert!(utime_instant(f64::NAN).is_none());
}

fn no_rules() -> IgnoreRules {
    IgnoreRules::new([""; 0], [""; 0])
}

fn write(root: &Path, rel: &str, text: &str) {
    let path = root.join(rel);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, text).unwrap();
}

/// A repository of `a.py` and `pkg/b.py` synced once by the frame.
fn synced(scratch: &Scratch) -> (std::path::PathBuf, std::path::PathBuf, std::path::PathBuf) {
    synced_files(scratch, &[("a.py", "a"), ("pkg/b.py", "b")])
}

/// A repository of `files` synced once by the frame: its cache and folder
/// times published, the cache stamped now.
fn synced_files(
    scratch: &Scratch,
    files: &[(&str, &str)],
) -> (std::path::PathBuf, std::path::PathBuf, std::path::PathBuf) {
    let repo = scratch.0.join("repo");
    for (rel, text) in files {
        write(&repo, rel, text);
    }
    let state = scratch.0.join("state");
    let cache = state.join(HASH_CACHE_FILENAME);
    let mtimes = state.join(DIR_MTIMES_FILENAME);
    let engine = Engine::new(2).unwrap();
    let base = baseline(BaselineInputs {
        cache_path: &cache,
        force: false,
        single: false,
        cache_dead: false,
        project_mismatch: false,
        parser_changed: false,
        stale: BTreeSet::new(),
    });
    let changes = engine
        .changes(
            &base,
            ChangeInputs {
                repo: repo.as_os_str(),
                single: None,
                graph_paths: Some(HashSet::new()),
            },
            &no_rules(),
        )
        .unwrap();
    publish_hash_cache(&cache, changes.prepared.as_ref().unwrap(), now()).unwrap();
    save_dir_mtimes(&mtimes, changes.mtimes.as_ref().unwrap()).unwrap();
    (repo, cache, mtimes)
}

fn in_sync(repo: &Path, cache: &Path, mtimes: &Path) -> bool {
    Engine::new(2)
        .unwrap()
        .in_sync(
            &SyncInputs {
                repo: repo.as_os_str(),
                cache_path: cache,
                dir_mtimes_path: mtimes,
                discard_cache: false,
            },
            &no_rules(),
        )
        .unwrap()
}

#[test]
fn a_first_run_finds_every_file_new_and_records_each_folder() {
    let scratch = Scratch::new("state-first");
    let (repo, cache, mtimes) = synced(&scratch);

    let recorded = read_hash_cache(&cache).entries;
    assert_eq!(recorded.keys().collect::<Vec<_>>(), ["a.py", "pkg/b.py"]);
    assert_eq!(recorded.get("a.py"), md5_file(&repo.join("a.py")).as_ref());
    assert_eq!(
        read_dir_mtimes(&mtimes).keys().collect::<Vec<_>>(),
        [".", "pkg"]
    );
    assert!(in_sync(&repo, &cache, &mtimes));
}

#[test]
fn the_in_sync_check_sees_an_added_and_a_removed_file() {
    let scratch = Scratch::new("state-insync");
    let (repo, cache, mtimes) = synced(&scratch);

    write(&repo, "pkg/c.py", "c");
    assert!(!in_sync(&repo, &cache, &mtimes));
    fs::remove_file(repo.join("pkg/c.py")).unwrap();
    // The folder's mtime moved, but its listing is what was recorded.
    assert!(in_sync(&repo, &cache, &mtimes));
    fs::remove_file(repo.join("pkg/b.py")).unwrap();
    assert!(!in_sync(&repo, &cache, &mtimes));
}

#[test]
fn a_cached_hash_at_or_under_the_cache_mtime_is_kept_unread() {
    let scratch = Scratch::new("state-reuse");
    let (repo, cache, _mtimes) = synced(&scratch);
    // The cache vouches for a hash no read of the file would give.
    let mut forged = read_hash_cache(&cache).entries;
    forged.insert("a.py".to_owned(), "0".repeat(32));
    publish_hash_cache(&cache, &forged, now()).unwrap();
    let engine = Engine::new(2).unwrap();
    let base = baseline(BaselineInputs {
        cache_path: &cache,
        force: false,
        single: false,
        cache_dead: false,
        project_mismatch: false,
        parser_changed: false,
        stale: BTreeSet::new(),
    });

    let changes = engine
        .changes(
            &base,
            ChangeInputs {
                repo: repo.as_os_str(),
                single: None,
                graph_paths: Some(HashSet::new()),
            },
            &no_rules(),
        )
        .unwrap();

    if cfg!(windows) {
        // No time there says a file's bytes are unchanged, so a cached file
        // is always hashed: the real digest replaces the forged one, and the
        // file is re-parsed as a known one.
        assert_eq!(
            changes.hashes.get("a.py"),
            md5_file(&repo.join("a.py")).as_ref()
        );
        assert_eq!(changes.changed, [("a.py".to_owned(), false)]);
    } else {
        assert_eq!(changes.hashes.get("a.py"), Some(&"0".repeat(32)));
        assert!(changes.changed.is_empty());
    }
    assert!(changes.deleted.is_empty());
}

/// A cache naming `a.py` by `md5`, two well-named files whose hashes are
/// unusable, and a name from before #3722.
fn unusable_cache(md5: &str) -> String {
    format!(
        r#"{{"a.py": "{md5}", "b.py": "bad\udcff", "c.py": null, "pkg/bad\udcff.py": "{md5}"}}"#
    )
}

/// `path`'s mtime set back to `held`, as `os.utime` sets it. On POSIX the
/// owner sets a file's or a folder's times through a handle open for
/// reading; Windows's `SetFileTime` needs one that may write attributes,
/// which a handle open for writing may (the folders are held on POSIX only).
fn hold_mtime(path: &Path, held: std::time::SystemTime) {
    fs::OpenOptions::new()
        .read(true)
        .write(cfg!(windows))
        .open(path)
        .unwrap()
        .set_times(fs::FileTimes::new().set_modified(held))
        .unwrap();
}

fn modified(path: &Path) -> std::time::SystemTime {
    fs::metadata(path).unwrap().modified().unwrap()
}

#[test]
fn a_bad_name_is_dropped_and_a_bad_hash_kept_as_unreadable() {
    let scratch = Scratch::new("state-unusable");
    let (repo, cache, mtimes) =
        synced_files(&scratch, &[("a.py", "a"), ("b.py", "b"), ("c.py", "c")]);
    let md5 = md5_file(&repo.join("a.py")).unwrap();
    let stamp = modified(&cache);
    fs::write(&cache, unusable_cache(&md5)).unwrap();
    hold_mtime(&cache, stamp);

    let read = read_hash_cache(&cache);
    assert_eq!(read.error, None);
    assert_eq!(
        read.entries.iter().collect::<Vec<_>>(),
        [
            ("a.py", &md5),
            ("b.py", &UNREADABLE.to_owned()),
            ("c.py", &UNREADABLE.to_owned()),
        ]
    );

    // `b.py` edited in place, its folder's time held: only its cache entry
    // can tell the in-sync check of the edit. Dropped, it left `a.py` alone,
    // unchanged.
    let folder = modified(&repo);
    write(&repo, "b.py", "b, edited");
    #[cfg(unix)]
    hold_mtime(&repo, folder);
    assert_eq!(modified(&repo), folder);
    assert!(!in_sync(&repo, &cache, &mtimes));

    // Hashed whatever their times, and known, so neither is new; nothing
    // is deleted.
    let base = baseline(BaselineInputs {
        cache_path: &cache,
        force: false,
        single: false,
        cache_dead: false,
        project_mismatch: false,
        parser_changed: false,
        stale: BTreeSet::new(),
    });
    let changes = Engine::new(2)
        .unwrap()
        .changes(
            &base,
            ChangeInputs {
                repo: repo.as_os_str(),
                single: None,
                graph_paths: Some(HashSet::new()),
            },
            &no_rules(),
        )
        .unwrap();
    assert_eq!(
        changes.changed,
        [("b.py".to_owned(), false), ("c.py".to_owned(), false)]
    );
    assert_eq!(
        changes.hashes.get("b.py"),
        md5_file(&repo.join("b.py")).as_ref()
    );
    assert!(changes.deleted.is_empty());
}

#[cfg(unix)]
#[test]
fn resolve_follows_dangling_links_and_stops_on_cycles() {
    use std::os::unix::fs::symlink;

    let scratch = Scratch::new("resolve-dangling");
    let root = resolve(&scratch.0);

    // Dangling relative symlink (and a child path beneath it).
    let dangling = scratch.0.join("vanished");
    symlink("gone", &dangling).unwrap();
    assert_eq!(resolve(&dangling), root.join("gone"));
    assert_eq!(
        resolve(&dangling.join("leaf.py")),
        root.join("gone/leaf.py")
    );

    // Chained dangling symlinks.
    let chain = scratch.0.join("first");
    symlink("vanished", &chain).unwrap();
    assert_eq!(resolve(&chain), root.join("gone"));

    // Symlink cycle terminates cleanly without unbounded recursion.
    let loop_a = scratch.0.join("loop_a");
    let loop_b = scratch.0.join("loop_b");
    symlink("loop_b", &loop_a).unwrap();
    symlink("loop_a", &loop_b).unwrap();
    assert_eq!(resolve(&loop_a), root.join("loop_a"));
}

#[cfg(unix)]
#[test]
fn single_file_under_unreadable_parent_is_unreadable_not_gone() {
    use std::os::unix::fs::PermissionsExt;

    let scratch = Scratch::new("single-unreadable-parent");
    let pkg = scratch.0.join("pkg");
    fs::create_dir(&pkg).unwrap();
    let target = pkg.join("a.py");
    fs::write(&target, "def a():\n    return 1\n").unwrap();
    let hash = md5_file(&target).unwrap();

    let cache_path = scratch.0.join("hashes.json");
    let mut old = Entries::new();
    old.insert("pkg/a.py".to_owned(), hash);
    old.insert("b.py".to_owned(), "deadbeef".to_owned());
    publish_hash_cache(&cache_path, &old, now()).unwrap();

    fs::set_permissions(&pkg, fs::Permissions::from_mode(0o000)).unwrap();
    struct Restore<'a>(&'a Path);
    impl Drop for Restore<'_> {
        fn drop(&mut self) {
            let _ = fs::set_permissions(self.0, fs::Permissions::from_mode(0o755));
        }
    }
    let _guard = Restore(&pkg);

    // Root ignores mode bits; skip if stat still succeeds.
    if fs::metadata(&target).is_ok() {
        return;
    }

    let base = baseline(BaselineInputs {
        cache_path: &cache_path,
        force: false,
        single: true,
        cache_dead: false,
        project_mismatch: false,
        parser_changed: false,
        stale: BTreeSet::new(),
    });
    let engine = Engine::new(1).unwrap();
    let changes = engine
        .changes(
            &base,
            ChangeInputs {
                repo: scratch.0.as_os_str(),
                single: Some(SingleTarget {
                    path: target.clone(),
                    key: Some("pkg/a.py".to_owned()),
                }),
                graph_paths: None,
            },
            &no_rules(),
        )
        .unwrap();

    assert_eq!(changes.gone, None);
    assert!(changes.deleted.is_empty());
    assert!(changes.unreadable.contains("pkg/a.py"));
    assert_eq!(changes.hashes.get("pkg/a.py").map(String::as_str), Some(UNREADABLE));
}

#[cfg(unix)]
#[test]
fn single_file_that_can_never_be_read_again_is_gone() {
    use std::os::unix::fs::symlink;

    // A dangling link where the file was, and a file where its folder was:
    // gone for good, as `vanished` judges any path (#3943 review).
    for (name, replace) in [
        ("single-dangling", true),
        ("single-parent-a-file", false),
    ] {
        let scratch = Scratch::new(name);
        let pkg = scratch.0.join("pkg");
        fs::create_dir(&pkg).unwrap();
        let target = pkg.join("a.py");
        fs::write(&target, "def a():\n    return 1\n").unwrap();
        let hash = md5_file(&target).unwrap();
        let cache_path = scratch.0.join("hashes.json");
        let mut old = Entries::new();
        old.insert("pkg/a.py".to_owned(), hash);
        publish_hash_cache(&cache_path, &old, now()).unwrap();
        if replace {
            fs::remove_file(&target).unwrap();
            symlink(scratch.0.join("nowhere.py"), &target).unwrap();
        } else {
            fs::remove_dir_all(&pkg).unwrap();
            fs::write(&pkg, "not a folder\n").unwrap();
        }

        let base = baseline(BaselineInputs {
            cache_path: &cache_path,
            force: false,
            single: true,
            cache_dead: false,
            project_mismatch: false,
            parser_changed: false,
            stale: BTreeSet::new(),
        });
        let changes = Engine::new(1)
            .unwrap()
            .changes(
                &base,
                ChangeInputs {
                    repo: scratch.0.as_os_str(),
                    single: Some(SingleTarget {
                        path: target.clone(),
                        key: Some("pkg/a.py".to_owned()),
                    }),
                    graph_paths: None,
                },
                &no_rules(),
            )
            .unwrap();

        assert_eq!(changes.gone.as_deref(), Some("pkg/a.py"), "{name}");
        assert!(!changes.unreadable.contains("pkg/a.py"), "{name}");
    }
}
