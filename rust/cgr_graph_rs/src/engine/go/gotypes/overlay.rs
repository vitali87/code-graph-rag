//! The overlay that keeps every pipe, socket and device out of the helper's
//! loads (#3736, #3744), as `frontend.py` builds it: each one under the
//! repository, in every folder including those cgr ignores, and each link
//! to one, by absolute path; and those under each folder a local `replace`
//! or the active `go.work` has Go load from, outside the repository or
//! reached through a link, spelled as Go joins them, the listing bounded
//! and never following a link. With a GOFLAGS `-modfile`, the `replace`
//! of each module is read from that file, and a workspace sends the loads
//! nowhere, since Go refuses `-modfile` in one (#3797). One file,
//! `{"Replace": {path: ""}}` in a folder of its own, serves every anchor of
//! the run, and none is written when there is nothing to hide.

use std::collections::BTreeSet;
use std::ffi::{OsStr, OsString};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use super::build::go_env;
use super::events::{self, text, Events, Field};
use super::goflags::modfile_flag;
use super::process::{self, Finished};
use super::pypath::{
    abspath, dirname, is_within, islink, join, lexists, normpath, parts_below, realpath,
};
use super::pytext::{code_points, lossy_text, os_text, shlex_join, spawn_error_text, timeout_text};
use super::Limits;
use crate::engine::go::read_head;
use crate::engine::ignore::python_str::strip;
use crate::engine::state::json::{document, Node, Text};
use crate::json_text::push_string;

const GO_MOD: &str = "go.mod";
const GO_WORK: &str = "go.work";
/// A go.mod that does not mention this has no `replace` to read.
const REPLACE_KEYWORD: &str = "replace";
const MOD_EDIT_JSON: [&str; 3] = ["mod", "edit", "-json"];
const WORK_EDIT_JSON: [&str; 3] = ["work", "edit", "-json"];
const ENV_GOWORK: [&str; 2] = ["env", "GOWORK"];
pub(super) const GOWORK: &str = "GOWORK";
pub(super) const GOWORK_OFF: &str = "off";
/// The GOWORK values that have Go look for a go.work in the folders above.
const GOWORK_SEARCH: [&str; 2] = ["", "auto"];
/// Go spells its working folder as PWD does when PWD names that folder.
const PWD: &str = "PWD";
const JSON_REPLACE: &str = "Replace";
const JSON_NEW: &str = "New";
const JSON_PATH: &str = "Path";
const JSON_VERSION: &str = "Version";
const JSON_USE: &str = "Use";
const JSON_DISK_PATH: &str = "DiskPath";
pub const OVERLAY_FILE: &str = "overlay.json";
const OVERLAY_DIR_PREFIX: &str = "cgr-go-overlay";

/// Overlay folders made by this process, so two runs at once never share a
/// name.
static OVERLAYS: AtomicU64 = AtomicU64::new(0);

/// The pipes, sockets and devices under `root`, and links to one, each
/// spelled from `root`, and whether the listing ended within `limit`
/// entries (`_special_entries`). Links are never followed, so no listing
/// loops; a folder that cannot be listed is passed over, and one that fails
/// part way keeps what it listed.
pub fn special_entries(root: &Path, limit: Option<usize>) -> (Vec<PathBuf>, bool) {
    let mut found = Vec::new();
    let mut seen = 0usize;
    let mut pending = vec![root.to_path_buf()];
    while let Some(folder) = pending.pop() {
        let Ok(entries) = fs::read_dir(&folder) else {
            continue;
        };
        for entry in entries {
            let Ok(entry) = entry else {
                break;
            };
            seen += 1;
            if limit.is_some_and(|limit| seen > limit) {
                return (found, false);
            }
            let path = join(&folder, Path::new(&entry.file_name()));
            let kind = entry.file_type().ok();
            if kind.is_some_and(|kind| kind.is_dir()) {
                pending.push(path);
                continue;
            }
            if kind.is_some_and(|kind| kind.is_file()) {
                continue;
            }
            // A link `readlink` cannot read ends the folder's listing, as
            // the `OSError` it raises in Python does.
            match is_special(&path) {
                Ok(true) => found.push(path),
                Ok(false) => {}
                Err(_) => break,
            }
        }
    }
    (found, true)
}

/// `is_special_file_entry`: `lstat` says neither a file, a folder nor a
/// link; an entry it cannot read is not special.
fn is_special_entry(path: &Path) -> bool {
    fs::symlink_metadata(path).is_ok_and(|metadata| {
        let kind = metadata.file_type();
        !(kind.is_file() || kind.is_dir() || kind.is_symlink())
    })
}

/// `_is_special`: a pipe, socket or device, or a link to one, its target
/// found by `os.path.realpath`.
fn is_special(path: &Path) -> std::io::Result<bool> {
    if is_special_entry(path) {
        return Ok(true);
    }
    if !islink(path) {
        return Ok(false);
    }
    Ok(is_special_entry(&realpath(path)?))
}

/// `_special_files(repo)`: every special entry under the repository.
fn special_files(repo: &Path) -> Vec<PathBuf> {
    special_entries(&abspath(repo), None).0
}

/// `_go_output(go, args, folder)`: what `go args` prints, run in `folder`
/// (with PWD naming it) when one is given, or `None` after a debug line.
fn go_output(
    go: &Path,
    args: &[OsString],
    folder: Option<&Path>,
    limits: &Limits,
    events: &mut Events,
) -> Option<String> {
    let mut env = go_env();
    if let Some(folder) = folder {
        env.set(PWD, folder.as_os_str());
    }
    let argv: Vec<String> = std::iter::once(go.as_os_str())
        .chain(args.iter().map(OsString::as_os_str))
        .map(os_text)
        .collect();
    let failed = |error: String, events: &mut Events| {
        events.debug(
            events::QUERY_FAILED,
            vec![("command", text(shlex_join(&argv))), ("error", text(error))],
        );
        None
    };
    match process::run(go, args, folder, &env, limits.query) {
        Finished::Exited {
            code: 0, stdout, ..
        } => Some(lossy_text(&stdout)),
        Finished::Exited { stderr, .. } => failed(strip(&lossy_text(&stderr)).to_owned(), events),
        Finished::TimedOut => failed(timeout_text(&argv, limits.query), events),
        Finished::NotStarted(error) => failed(spawn_error_text(&error, &argv[0]), events),
    }
}

/// A `dict` of `go mod edit -json`'s or `go work edit -json`'s answer: each
/// member's last value.
type View = Vec<(Text, Node)>;

/// `_edit_view(go, args, file)`: the file as Go's own parser reads it, or
/// empty when it cannot be read.
fn edit_view(go: &Path, args: &[&str], file: &Path, limits: &Limits, events: &mut Events) -> View {
    if !file.is_file() {
        return View::new();
    }
    let mut argv: Vec<OsString> = args.iter().map(OsString::from).collect();
    argv.push(file.as_os_str().to_owned());
    let Some(output) = go_output(go, &argv, None, limits, events) else {
        return View::new();
    };
    match document(&output) {
        Ok(Node::Object(members)) => members,
        _ => View::new(),
    }
}

fn last<'a>(members: &'a [(Text, Node)], name: &str) -> Option<&'a Node> {
    members
        .iter()
        .rev()
        .find(|(key, _)| key.as_deref() == Some(name))
        .map(|(_, value)| value)
}

/// `_entries(view, key)`: the `dict`s a list of the view holds.
fn entries<'a>(view: &'a [(Text, Node)], key: &str) -> Vec<&'a [(Text, Node)]> {
    match last(view, key) {
        Some(Node::Array(items)) => items
            .iter()
            .filter_map(|item| match item {
                Node::Object(members) => Some(members.as_slice()),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    }
}

/// Python's truth of a JSON value.
fn truthy(node: &Node) -> bool {
    match node {
        Node::Null => false,
        Node::Bool(value) => *value,
        Node::Int(token) => token.trim_start_matches('-').bytes().any(|b| b != b'0'),
        Node::Float(value) => *value != 0.0,
        // A str holding a lone surrogate is not empty either.
        Node::Str(text) => text.as_ref().is_none_or(|text| !text.is_empty()),
        Node::Array(items) => !items.is_empty(),
        Node::Object(members) => !members.is_empty(),
    }
}

/// A non-empty str a view names.
fn path_of(node: Option<&Node>) -> Option<String> {
    match node {
        Some(Node::Str(Some(path))) if !path.is_empty() => Some(path.clone()),
        _ => None,
    }
}

/// `_local_replace_paths(view)`: the folder each `replace` names; a target
/// that carries a version is a module Go fetches, not a folder.
fn local_replace_paths(view: &[(Text, Node)]) -> Vec<String> {
    entries(view, JSON_REPLACE)
        .into_iter()
        .filter_map(|entry| match last(entry, JSON_NEW) {
            Some(Node::Object(new)) if !last(new, JSON_VERSION).is_some_and(truthy) => {
                path_of(last(new, JSON_PATH))
            }
            _ => None,
        })
        .collect()
}

/// `_use_paths(view)`: the folder of each module a go.work uses.
fn use_paths(view: &[(Text, Node)]) -> Vec<String> {
    entries(view, JSON_USE)
        .into_iter()
        .filter_map(|entry| path_of(last(entry, JSON_DISK_PATH)))
        .collect()
}

/// `_joined(folder, paths)`: each path resolved against `folder` as Go
/// resolves it, joined and cleaned by its spelling.
fn joined(folder: &Path, paths: &[String]) -> Vec<PathBuf> {
    paths
        .iter()
        .map(|path| normpath(&join(folder, Path::new(path))))
        .collect()
}

/// `_mentions(path, word)`: a regular file whose UTF-8 text holds `word`.
fn mentions(path: &Path, word: &str) -> bool {
    path.is_file()
        && read_head(path, usize::MAX)
            .and_then(|bytes| String::from_utf8(bytes).ok())
            .is_some_and(|source| source.contains(word))
}

/// `Path(folder) / path` as pathlib spells it: the `.` parts of `path`
/// dropped, its doubled and closing separators too, and an absolute `path`
/// in the folder's place. Unlike `os.path.join`, nothing is joined by its
/// spelling alone.
fn pathlib_joined(folder: &Path, path: &Path) -> PathBuf {
    let mut joined = folder.to_path_buf();
    for part in path.components() {
        if part != Component::CurDir {
            joined.push(part.as_os_str());
        }
    }
    joined
}

/// `_local_replace_targets(go, module, modfile)`: the folder each local
/// `replace` of the module's module file names, joined to the module's
/// folder wherever the file is. That file is `modfile`, a -modfile path Go
/// opens from the module's folder, where the loads run; without one it is
/// the module's go.mod.
fn local_replace_targets(
    go: &Path,
    module: &Path,
    modfile: &OsStr,
    limits: &Limits,
    events: &mut Events,
) -> Vec<PathBuf> {
    let gomod = if modfile.is_empty() {
        module.join(GO_MOD)
    } else {
        pathlib_joined(module, Path::new(modfile))
    };
    if !mentions(&gomod, REPLACE_KEYWORD) {
        return Vec::new();
    }
    let view = edit_view(go, &MOD_EDIT_JSON, &gomod, limits, events);
    joined(module, &local_replace_paths(&view))
}

/// `_workfile_above(folder)`: whether `folder` or one above it holds an
/// entry named go.work.
fn workfile_above(folder: &Path) -> bool {
    let mut folder = folder.to_path_buf();
    while !lexists(&join(&folder, Path::new(GO_WORK))) {
        let parent = dirname(&folder);
        if parent == folder {
            return false;
        }
        folder = parent;
    }
    true
}

/// `_active_workfile(go, module)`: the go.work the helper's loads in
/// `module` use, as `go env GOWORK` names it there; not asked when GOWORK
/// is `off`, nor when it is unset and no folder above holds one.
fn active_workfile(
    go: &Path,
    module: &Path,
    limits: &Limits,
    events: &mut Events,
) -> Option<PathBuf> {
    let chosen = std::env::var_os(GOWORK).unwrap_or_default();
    if chosen == GOWORK_OFF {
        return None;
    }
    if GOWORK_SEARCH.iter().any(|value| chosen == *value) && !workfile_above(module) {
        return None;
    }
    let args: Vec<OsString> = ENV_GOWORK.iter().map(OsString::from).collect();
    let output = go_output(go, &args, Some(module), limits, events).unwrap_or_default();
    let workfile = strip(&output);
    (!workfile.is_empty() && workfile != GOWORK_OFF).then(|| PathBuf::from(workfile))
}

/// `_workspace_folders(go, workfile)`: the modules a go.work uses and the
/// folders its own `replace` names, each joined to its folder.
fn workspace_folders(
    go: &Path,
    workfile: &Path,
    limits: &Limits,
    events: &mut Events,
) -> (Vec<PathBuf>, Vec<PathBuf>) {
    let view = edit_view(go, &WORK_EDIT_JSON, workfile, limits, events);
    let base = dirname(workfile);
    (
        joined(&base, &use_paths(&view)),
        joined(&base, &local_replace_paths(&view)),
    )
}

/// The distinct items of `items`, in their first places (`dict.fromkeys`).
fn distinct<T: Clone + Ord>(items: impl IntoIterator<Item = T>) -> Vec<T> {
    let mut seen = BTreeSet::new();
    items
        .into_iter()
        .filter(|item| seen.insert(item.clone()))
        .collect()
}

/// `{module: _active_workfile(go, module) for module in modules}`: each
/// module asked in turn, each kept once, in its first place, with the
/// answer of its last asking.
fn active_workfiles(
    go: &Path,
    modules: &[PathBuf],
    limits: &Limits,
    events: &mut Events,
) -> Vec<(PathBuf, Option<PathBuf>)> {
    let mut active: Vec<(PathBuf, Option<PathBuf>)> = Vec::new();
    for module in modules {
        let workfile = active_workfile(go, module, limits, events);
        match active.iter_mut().find(|(seen, _)| seen == module) {
            Some(entry) => entry.1 = workfile,
            None => active.push((module.clone(), workfile)),
        }
    }
    active
}

/// `_loaded_folders(go, anchors)`: each folder a local `replace` or the
/// active workspace has the helper's loads read, spelled as Go spells it.
/// Under a GOFLAGS `-modfile` only the `replace` of that file counts, in
/// each module no workspace holds: Go refuses `-modfile` in a workspace
/// before it loads a package (#3797).
fn loaded_folders(
    go: &Path,
    anchors: &[PathBuf],
    limits: &Limits,
    events: &mut Events,
) -> Vec<PathBuf> {
    let mut modules: Vec<PathBuf> = anchors.iter().map(|anchor| abspath(anchor)).collect();
    let active = active_workfiles(go, &modules, limits, events);
    let modfile = modfile_flag();
    if !modfile.is_empty() {
        let mut folders = Vec::new();
        for (module, workfile) in &active {
            if workfile.is_none() {
                folders.extend(local_replace_targets(go, module, &modfile, limits, events));
            }
        }
        return folders;
    }
    let workfiles = distinct(
        active
            .into_iter()
            .filter_map(|(_, workfile)| workfile)
            .collect::<Vec<_>>(),
    );
    let mut folders = Vec::new();
    for workfile in workfiles {
        let (used, replaced) = workspace_folders(go, &workfile, limits, events);
        modules.extend(used.iter().cloned());
        folders.extend(used);
        folders.extend(replaced);
    }
    for module in distinct(modules) {
        folders.extend(local_replace_targets(
            go,
            &module,
            OsStr::new(""),
            limits,
            events,
        ));
    }
    folders
}

/// `_listed_with_repository(repo, target)`: whether the repository's own
/// listing spells each entry of `target` as Go opens it, true of a folder
/// inside it that no link leads to on the way down.
fn listed_with_repository(repo: &Path, target: &Path) -> bool {
    if !is_within(repo, target) {
        return false;
    }
    let mut current = repo.to_path_buf();
    for part in parts_below(repo, target) {
        current = join(&current, Path::new(&part));
        if islink(&current) {
            return false;
        }
    }
    true
}

/// `_reached_special_files(go, repo, anchors)`: the special entries Go opens
/// under a spelling the repository's listing never gives (#3744).
fn reached_special_files(
    go: &Path,
    repo: &Path,
    anchors: &[PathBuf],
    limits: &Limits,
    events: &mut Events,
) -> Vec<PathBuf> {
    let repo = abspath(repo);
    let mut found = Vec::new();
    for folder in distinct(loaded_folders(go, anchors, limits, events)) {
        if listed_with_repository(&repo, &folder) {
            continue;
        }
        let (entries, complete) = special_entries(&folder, Some(limits.listing));
        if !complete {
            events.warn(
                events::REPLACE_LISTING_CUT,
                vec![
                    ("target", Field::Path(folder.clone())),
                    ("limit", Field::Int(limits.listing as i64)),
                ],
            );
        }
        found.extend(entries);
    }
    found
}

/// Every path the overlay leaves out, sorted as Python sorts them.
pub fn hidden_paths(
    go: &Path,
    repo: &Path,
    anchors: &[PathBuf],
    limits: &Limits,
    events: &mut Events,
) -> Vec<PathBuf> {
    let mut special: Vec<PathBuf> = special_files(repo);
    special.extend(reached_special_files(go, repo, anchors, limits, events));
    let mut keyed: Vec<(Vec<u32>, PathBuf)> = special
        .into_iter()
        .map(|path| (code_points(path.as_os_str()), path))
        .collect();
    keyed.sort();
    keyed.dedup_by(|a, b| a.0 == b.0);
    keyed.into_iter().map(|(_, path)| path).collect()
}

/// A path as `json.dumps` writes the str Python holds for it: a lone
/// surrogate escaped as itself.
fn push_path(out: &mut String, path: &Path) {
    out.push('"');
    for c in os_text(path.as_os_str()).chars() {
        match c as u32 {
            code @ 0x10_F800..=0x10_FFFF => {
                out.push_str(&format!("\\u{:04x}", code - 0x10_F800 + 0xD800));
            }
            _ => {
                let mut one = String::new();
                push_string(&mut one, c.encode_utf8(&mut [0; 4]));
                out.push_str(&one[1..one.len() - 1]);
            }
        }
    }
    out.push('"');
}

/// `json.dumps({"Replace": dict.fromkeys(paths, "")})`.
pub fn overlay_text(paths: &[PathBuf]) -> String {
    let mut out = String::from("{");
    push_string(&mut out, JSON_REPLACE);
    out.push_str(": {");
    for (index, path) in paths.iter().enumerate() {
        if index > 0 {
            out.push_str(", ");
        }
        push_path(&mut out, path);
        out.push_str(": \"\"");
    }
    out.push_str("}}");
    out
}

/// The overlay's folder, removed when dropped (`TemporaryDirectory`).
pub struct Overlay {
    folder: PathBuf,
    pub file: PathBuf,
}

impl Drop for Overlay {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.folder);
    }
}

/// A maker of folders only this user may enter, as `mkdtemp` makes them.
fn private_folders() -> fs::DirBuilder {
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        let mut builder = fs::DirBuilder::new();
        builder.mode(0o700);
        builder
    }
    #[cfg(not(unix))]
    fs::DirBuilder::new()
}

/// `_overlay_without(paths)`: an overlay file leaving `paths` out of the
/// helper's build, in a new folder only this user may enter, or `None`
/// when there are none (or no folder can be made: the run then goes on
/// without one, as before #3736).
pub fn overlay_without(paths: &[PathBuf]) -> Option<Overlay> {
    if paths.is_empty() {
        return None;
    }
    let base = std::env::temp_dir();
    let builder = private_folders();
    for _ in 0..100 {
        let count = OVERLAYS.fetch_add(1, Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |since| since.subsec_nanos());
        let folder = base.join(format!(
            "{OVERLAY_DIR_PREFIX}-{}-{count}-{nanos}",
            std::process::id()
        ));
        if builder.create(&folder).is_err() {
            continue;
        }
        let file = folder.join(OVERLAY_FILE);
        let overlay = Overlay { folder, file };
        return fs::write(&overlay.file, overlay_text(paths))
            .is_ok()
            .then_some(overlay);
    }
    None
}
