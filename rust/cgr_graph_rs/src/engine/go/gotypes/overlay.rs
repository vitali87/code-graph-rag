//! The overlay that keeps every pipe, socket and device out of the helper's
//! loads (#3736, #3744), as `frontend.py` builds it: each one under the
//! repository, in every folder including those cgr ignores, and each link
//! to one, by absolute path; and those under each folder a local `replace`
//! or the active `go.work` has Go load from, outside the repository or
//! reached through a link, spelled as Go joins them, the listing bounded.
//! A link to a folder is followed, as Go opens a package behind one by the
//! link's spelling (#3814): every folder no link leads to is listed first,
//! then each linked folder, by the link's path and bounded on its own,
//! stopping at a link back to a folder on its way down. With a GOFLAGS
//! `-modfile`, the `replace` of each module is read from that file, and a
//! workspace sends that module's loads nowhere, since Go refuses
//! `-modfile` in one (#3797). GOFLAGS and GOWORK are each module's, kept
//! in Go's settings file or not (`go_env`, PR #3804 review). One file,
//! `{"Replace": {path: ""}}` in a folder of its own, serves every anchor of
//! the run, and none is written when there is nothing to hide.

use std::collections::{BTreeSet, VecDeque};
use std::ffi::{OsStr, OsString};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use super::analysis_env;
use super::events::{self, text, Events, Field};
use super::go_env::go_setting;
use super::goflags::modfile_flag;
use super::process::{self, Env, Finished};
use super::pypath::{abspath, dirname, is_within, islink, join, lexists, normpath, parts_below};
use super::pytext::{code_points, lossy_text, os_text, shlex_join, spawn_error_text, timeout_text};
use super::Limits;
use crate::engine::ignore::python_str::strip;
use crate::engine::lstat::{is_junction_left_out, lstat_kind, Kind, WalkRoot};
use crate::engine::read::read_head;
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

/// A folder's identity as `os.stat` gives it, `(st_dev, st_ino)`.
type FolderId = (u64, u128);

/// What `os.stat` says of an entry, a link followed.
enum Followed {
    /// A folder, and its identity unless its inode is 0.
    Folder(Option<FolderId>),
    File,
    /// A pipe, socket or device.
    Special,
}

/// `os.stat(path)`, `None` when it raises. A link Windows cannot follow is
/// a file to CPython, as no disk entry there is special.
fn followed(path: &Path) -> Option<Followed> {
    let metadata = fs::metadata(path).ok()?;
    let kind = metadata.file_type();
    Some(if kind.is_dir() {
        Followed::Folder(folder_id(path, &metadata))
    } else if kind.is_file() || kind.is_symlink() {
        Followed::File
    } else {
        Followed::Special
    })
}

#[cfg(unix)]
fn folder_id(_path: &Path, metadata: &fs::Metadata) -> Option<FolderId> {
    use std::os::unix::fs::MetadataExt;
    (metadata.ino() != 0).then(|| (metadata.dev(), u128::from(metadata.ino())))
}

/// The volume's serial number and the file's id, as CPython's `os.stat`
/// reads them on Windows: the 128-bit id where the file system gives one,
/// else the 64-bit file index.
#[cfg(windows)]
fn folder_id(path: &Path, _metadata: &fs::Metadata) -> Option<FolderId> {
    let (volume, id) = windows::file_id(path)?;
    (id != 0).then_some((volume, id))
}

#[cfg(not(any(unix, windows)))]
fn folder_id(_path: &Path, _metadata: &fs::Metadata) -> Option<FolderId> {
    None
}

#[cfg(windows)]
mod windows {
    use std::fs::OpenOptions;
    use std::mem;
    use std::os::windows::fs::OpenOptionsExt;
    use std::os::windows::io::AsRawHandle;
    use std::path::Path;

    use windows_sys::Win32::Storage::FileSystem::{
        FileIdInfo, GetFileInformationByHandle, GetFileInformationByHandleEx,
        BY_HANDLE_FILE_INFORMATION, FILE_FLAG_BACKUP_SEMANTICS, FILE_ID_INFO,
    };

    /// `(st_dev, st_ino)` of the file at `path`, links followed, `None`
    /// when it cannot be opened or read.
    pub(super) fn file_id(path: &Path) -> Option<(u64, u128)> {
        let file = OpenOptions::new()
            .access_mode(0)
            .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
            .open(path)
            .ok()?;
        let handle = file.as_raw_handle();
        // SAFETY: a plain C struct, which zeroes describe.
        let mut info: BY_HANDLE_FILE_INFORMATION = unsafe { mem::zeroed() };
        // SAFETY: the handle stays open for the call, which fills `info`.
        if unsafe { GetFileInformationByHandle(handle, &raw mut info) } == 0 {
            return None;
        }
        let index = (u128::from(info.nFileIndexHigh) << 32) | u128::from(info.nFileIndexLow);
        // SAFETY: as above.
        let mut id_info: FILE_ID_INFO = unsafe { mem::zeroed() };
        let size = u32::try_from(mem::size_of::<FILE_ID_INFO>()).ok()?;
        // SAFETY: the handle stays open, and `id_info` is a FILE_ID_INFO of
        // the size passed, which the call fills.
        let read = unsafe {
            GetFileInformationByHandleEx(handle, FileIdInfo, (&raw mut id_info).cast(), size)
        };
        if read == 0 {
            return Some((u64::from(info.dwVolumeSerialNumber), index));
        }
        let id = u128::from_le_bytes(id_info.FileId.Identifier);
        Some((id_info.VolumeSerialNumber, if id == 0 { index } else { id }))
    }
}

/// `_chain_dir_ids(folder, anchor)`: the identity of each folder from
/// `folder` up to `anchor`, by its spelling, so a link back to any of them
/// is a loop, while one folder reached by two links is listed under both.
fn chain_ids(folder: &Path, anchor: &Path) -> Vec<FolderId> {
    let mut ids = Vec::new();
    let mut current = folder.to_path_buf();
    loop {
        if let Some(Followed::Folder(Some(id))) = followed(&current) {
            ids.push(id);
        }
        if current.as_os_str() == anchor.as_os_str() {
            break;
        }
        let parent = dirname(&current);
        if parent.as_os_str() == current.as_os_str() {
            break;
        }
        current = parent;
    }
    ids
}

/// Where `_sort_entry` puts a listed entry.
enum Sorted {
    /// A folder to list next, no link and no junction the walk leaves out.
    Folder,
    /// A link to a folder that leads to none on its way down.
    Link,
    /// A pipe, socket or device, or a link to one.
    Special,
    Passed,
}

/// `_sort_entry(entry, folder, anchor, top, ...)`: an entry of `folder`, by
/// its own type as CPython reads it, a link by what it leads to.
fn sort_entry(
    entry: &fs::DirEntry,
    path: &Path,
    folder: &Path,
    anchor: &Path,
    top: &WalkRoot,
) -> Sorted {
    let kind = match entry.file_type() {
        Ok(kind) => Kind::of(kind, || path),
        Err(_) => return Sorted::Passed,
    };
    match kind {
        Kind::Folder if is_junction_left_out(path, top) => Sorted::Passed,
        Kind::Folder => Sorted::Folder,
        Kind::Link => sort_link(path, folder, anchor),
        Kind::Special if is_special_entry(path) => Sorted::Special,
        Kind::Special | Kind::File => Sorted::Passed,
    }
}

/// `_sort_link_entry`: a link to a folder is followed unless that folder
/// is one on the way down from `anchor` to `folder`; a link to a pipe,
/// socket or device is one; a dangling one is passed.
fn sort_link(path: &Path, folder: &Path, anchor: &Path) -> Sorted {
    match followed(path) {
        Some(Followed::Folder(id)) => {
            if id.is_none_or(|id| !chain_ids(folder, anchor).contains(&id)) {
                Sorted::Link
            } else {
                Sorted::Passed
            }
        }
        Some(Followed::Special) => Sorted::Special,
        Some(Followed::File) | None => Sorted::Passed,
    }
}

/// `is_special_file_entry`: `lstat` says neither a file, a folder nor a
/// link; an entry it cannot read is not special.
fn is_special_entry(path: &Path) -> bool {
    lstat_kind(path) == Some(Kind::Special)
}

/// `_walk_unlinked(root, limit)`: the pipes, sockets and devices in every
/// folder under `root` no link leads to, and the links to folders there,
/// each spelled from `root`, and whether the listing ended within `limit`
/// entries. A folder that cannot be listed is passed over, and one that
/// fails part way keeps what it listed.
fn walk_unlinked(root: &Path, limit: Option<usize>) -> (Vec<PathBuf>, Vec<PathBuf>, bool) {
    let top = WalkRoot::new(root);
    let (mut found, mut links) = (Vec::new(), Vec::new());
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
                return (found, links, false);
            }
            let path = join(&folder, Path::new(&entry.file_name()));
            match sort_entry(&entry, &path, &folder, root, &top) {
                Sorted::Folder => pending.push(path),
                Sorted::Link => links.push(path),
                Sorted::Special => found.push(path),
                Sorted::Passed => {}
            }
        }
    }
    (found, links, true)
}

/// `_walk_linked_subtree(link, anchor, limit)`: the pipes, sockets and
/// devices under the linked folder `link`, spelled through it, its own
/// folders first and then the links below it in the order found, each loop
/// back to a folder on the way down from `anchor` stopped; and whether the
/// listing ended within `limit` entries.
fn walk_linked_subtree(link: &Path, anchor: &Path, limit: usize) -> (Vec<PathBuf>, bool) {
    let top = WalkRoot::new(link);
    let mut found = Vec::new();
    let mut unlinked = vec![link.to_path_buf()];
    let mut nested: VecDeque<PathBuf> = VecDeque::new();
    let mut seen = 0usize;
    while let Some(folder) = unlinked.pop().or_else(|| nested.pop_front()) {
        let Ok(entries) = fs::read_dir(&folder) else {
            continue;
        };
        for entry in entries {
            let Ok(entry) = entry else {
                break;
            };
            seen += 1;
            if seen > limit {
                return (found, false);
            }
            let path = join(&folder, Path::new(&entry.file_name()));
            match sort_entry(&entry, &path, &folder, anchor, &top) {
                Sorted::Folder => unlinked.push(path),
                Sorted::Link => nested.push_back(path),
                Sorted::Special => found.push(path),
                Sorted::Passed => {}
            }
        }
    }
    (found, true)
}

fn listing_cut(target: &Path, limits: &Limits, events: &mut Events) {
    events.warn(
        events::REPLACE_LISTING_CUT,
        vec![
            ("target", Field::Path(target.to_path_buf())),
            ("limit", Field::Int(limits.listing as i64)),
        ],
    );
}

/// `_bounded_linked_entries(link, anchor)`: a linked folder's listing, cut
/// with a warning at the bound.
fn bounded_linked_entries(
    link: &Path,
    anchor: &Path,
    limits: &Limits,
    events: &mut Events,
) -> Vec<PathBuf> {
    let (entries, complete) = walk_linked_subtree(link, anchor, limits.listing);
    if !complete {
        listing_cut(link, limits, events);
    }
    entries
}

/// Each linked folder's listing, the links taken as Python sorts them.
fn linked_entries(
    mut links: Vec<PathBuf>,
    anchor: &Path,
    limits: &Limits,
    events: &mut Events,
) -> Vec<PathBuf> {
    links.sort_by_cached_key(|link| code_points(link.as_os_str()));
    links
        .iter()
        .flat_map(|link| bounded_linked_entries(link, anchor, limits, events))
        .collect()
}

/// `_special_files(repo)`: every pipe, socket or device in the repository,
/// or reached through a link inside it: every folder no link leads to,
/// unbounded, then each linked folder, bounded on its own.
pub fn special_files(repo: &Path, limits: &Limits, events: &mut Events) -> Vec<PathBuf> {
    let root = abspath(repo);
    let (mut found, links, _complete) = walk_unlinked(&root, None);
    found.extend(linked_entries(links, &root, limits, events));
    found
}

/// `_bounded_special_entries(folder)`: a `replace` or `use` folder's
/// special entries, its unlinked folders bounded first; once that listing
/// is cut, no linked folder is listed.
pub fn bounded_special_entries(
    folder: &Path,
    limits: &Limits,
    events: &mut Events,
) -> Vec<PathBuf> {
    let (mut found, links, complete) = walk_unlinked(folder, Some(limits.listing));
    if !complete {
        listing_cut(folder, limits, events);
        return found;
    }
    found.extend(linked_entries(links, folder, limits, events));
    found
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
    let mut env = analysis_env();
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
/// is `off`, nor when it is unset and no folder above holds one. GOWORK is
/// the one Go takes there, from the environment or else from its settings
/// file.
fn active_workfile(
    go: &Path,
    module: &Path,
    limits: &Limits,
    events: &mut Events,
) -> Option<PathBuf> {
    let chosen = go_setting(GOWORK, module, &Env::inherited());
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

/// `_loaded_folders(go, anchors)`: each folder a local `replace` or the
/// active workspace has the helper's loads read, spelled as Go spells it.
/// Under a GOFLAGS `-modfile` in a module only the `replace` of that file
/// counts, and none when a workspace holds the module: Go refuses
/// `-modfile` in a workspace before it loads a package (#3797). Each
/// module's GOFLAGS and GOWORK are its own, so each is asked in turn.
fn loaded_folders(
    go: &Path,
    anchors: &[PathBuf],
    limits: &Limits,
    events: &mut Events,
) -> Vec<PathBuf> {
    let mut folders = Vec::new();
    let mut modules: Vec<PathBuf> = Vec::new();
    let mut workfiles: Vec<PathBuf> = Vec::new();
    for module in anchors.iter().map(|anchor| abspath(anchor)) {
        let workfile = active_workfile(go, &module, limits, events);
        let modfile = modfile_flag(&module);
        if !modfile.is_empty() {
            if workfile.is_none() {
                folders.extend(local_replace_targets(go, &module, &modfile, limits, events));
            }
            continue;
        }
        modules.push(module);
        workfiles.extend(workfile);
    }
    for workfile in distinct(workfiles) {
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
        found.extend(bounded_special_entries(&folder, limits, events));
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
    let mut special: Vec<PathBuf> = special_files(repo, limits, events);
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

/// `path` from the working folder, as `os.path.abspath` makes it, or as it
/// is when the working folder cannot be read.
pub(crate) fn absolute_or_as_is(path: PathBuf) -> PathBuf {
    std::path::absolute(&path).unwrap_or(path)
}

/// The folders an overlay's folder is tried in, as `tempfile.gettempdir`
/// tries them: `TMPDIR`, `TEMP` and `TMP` when set, then the system's own,
/// then the working folder; each absolute, as `tempfile` makes Python's,
/// since the helper hands the path to `go`, which runs in each anchor's
/// folder (#3943 review).
fn temp_bases() -> Vec<PathBuf> {
    let mut bases: Vec<PathBuf> = ["TMPDIR", "TEMP", "TMP"]
        .into_iter()
        .filter_map(std::env::var_os)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .collect();
    #[cfg(windows)]
    bases.extend([r"C:\TEMP", r"C:\TMP", r"\TEMP", r"\TMP"].map(PathBuf::from));
    #[cfg(not(windows))]
    bases.extend(["/tmp", "/var/tmp", "/usr/tmp"].map(PathBuf::from));
    if let Ok(cwd) = std::env::current_dir() {
        bases.push(cwd);
    }
    bases.into_iter().map(absolute_or_as_is).collect()
}

/// An overlay leaving `paths` out, in a new folder under `base` only this
/// user may enter; why not, when no folder there can be made or written.
pub(super) fn overlay_in(base: &Path, paths: &[PathBuf]) -> Result<Overlay, String> {
    let builder = private_folders();
    let mut why = String::new();
    for _ in 0..100 {
        let count = OVERLAYS.fetch_add(1, Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |since| since.subsec_nanos());
        let folder = base.join(format!(
            "{OVERLAY_DIR_PREFIX}-{}-{count}-{nanos}",
            std::process::id()
        ));
        if let Err(error) = builder.create(&folder) {
            why = error.to_string();
            if error.kind() == std::io::ErrorKind::AlreadyExists {
                continue;
            }
            return Err(why);
        }
        let file = folder.join(OVERLAY_FILE);
        let overlay = Overlay { folder, file };
        return match fs::write(&overlay.file, overlay_text(paths)) {
            Ok(()) => Ok(overlay),
            // Dropping it removes the folder.
            Err(error) => Err(error.to_string()),
        };
    }
    Err(why)
}

/// `_overlay_without(paths)`: an overlay file leaving `paths` out of the
/// helper's build, in a new folder only this user may enter, or `None` when
/// there are none. Each folder `temp_bases` names is tried in turn; when
/// none takes it, the error says why, and the loads that needed it must not
/// run, as Python's never do: its `TemporaryDirectory` raises (#3943
/// review).
pub fn overlay_without(paths: &[PathBuf]) -> Result<Option<Overlay>, String> {
    if paths.is_empty() {
        return Ok(None);
    }
    let mut why = String::new();
    for base in temp_bases() {
        match overlay_in(&base, paths) {
            Ok(overlay) => return Ok(Some(overlay)),
            Err(error) => why = error,
        }
    }
    Err(why)
}
