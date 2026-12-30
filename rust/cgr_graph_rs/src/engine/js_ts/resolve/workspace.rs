//! The project's own JS/TS packages and what their manifests map a
//! specifier to (`codebase_rag/parsers/js_ts/module_paths.py`).
//!
//! - **Packages** (`discover_js_workspace_packages`): every `package.json`
//!   under the root, found by a walk of its own as `walk_tree` makes it: a
//!   folder named in `cs.IGNORE_PATTERNS` or not UTF-8 is pruned, a link to
//!   a folder is listed but not entered, a junction the repository walk
//!   leaves out is pruned. A manifest that is a link, no regular file, or
//!   resolves outside the root is refused, as is one that is no object or
//!   whose `name` is no str holding text. Ordered longest name first, then
//!   by name and by folder.
//! - **A specifier's target** (`resolve_js_workspace_import`): the first
//!   package, in that order, whose name is the specifier or a whole-segment
//!   prefix of it and whose manifest maps the rest to a source file.
//! - **The manifest** (`_manifest_targets`, `_exports_matches`,
//!   `_leaf_targets`): an `exports` string or an object of conditions alone
//!   maps the root; otherwise the exact key, else the pattern with the
//!   longest literal prefix, the longest key among those of one prefix, its
//!   `*` put in each target. Conditions are chosen in the manifest's order from the module
//!   system's (`import`, `module`, `default`, or `require`, `default`) and
//!   the importer's `customConditions`, a branch offering nothing passed
//!   over, a list's items each read, walked on a stack of its own. An
//!   `exports` of any value claims every subpath; without one the root
//!   also takes `main`, `module` and `types`, and a subpath it does not
//!   claim is tried as written and under `src`.
//! - **The source** (`_source_module`): a target inside the package, its
//!   module extension dropped, and with a build folder (`dist`, `build`,
//!   `out`, `lib`) leading it, the rest and the rest under `src` too, none
//!   of them through an ignored folder; each a source file of exactly that
//!   spelling in its folder, else a folder holding an `index` one. A path
//!   holding a lone surrogate names no file.
//! - **A tsconfig's base** (`configs`): what an `extends` entry
//!   naming a package can mean, its `exports` read as a `require` of a JSON
//!   file with TypeScript's own conditions.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use super::files::Files;
use super::paths::{
    holds_surrogate, joined, length, lexical, normpath, pure, CURRENT, PARENT, SLASH,
};
use super::tsconfig;
use super::value::{self, get, members, text};
use super::{INDEX_STEM, MODULE_EXTENSIONS};
use crate::engine::ignore::BUILTIN_IGNORED_DIRS;
use crate::engine::lstat::{is_junction_left_out, lstat_kind, Kind, WalkRoot};
use crate::engine::state;
use crate::engine::state::json::Node;

/// `cs.DEP_FILE_PACKAGE_JSON`.
pub const DEP_FILE_PACKAGE_JSON: &str = "package.json";
/// The manifest's keys resolution reads (`cs.JS_PACKAGE_*`).
pub const JS_PACKAGE_NAME_KEY: &str = "name";
pub const JS_PACKAGE_EXPORTS_KEY: &str = "exports";
pub const JS_PACKAGE_ENTRY_KEYS: [&str; 3] = ["main", "module", "types"];
/// `cs.JS_EXPORTS_WILDCARD`.
pub const JS_EXPORTS_WILDCARD: char = '*';
/// The conditions an ES import and a `require` select
/// (`cs.JS_EXPORT_CONDITIONS`, `cs.JS_REQUIRE_CONDITIONS`).
pub const JS_EXPORT_CONDITIONS: [&str; 3] = ["default", "import", "module"];
pub const JS_REQUIRE_CONDITIONS: [&str; 2] = ["default", "require"];
/// `cs.JS_BUILD_OUTPUT_DIRS` and `cs.JS_SOURCE_DIR`.
pub const JS_BUILD_OUTPUT_DIRS: [&str; 4] = ["build", "dist", "lib", "out"];
pub const JS_SOURCE_DIR: &str = "src";

/// The manifest field naming the package's own
/// tsconfig.
const JS_PACKAGE_TSCONFIG_KEY: &str = "tsconfig";
/// What an `extends` selects beside a
/// `require`'s conditions.
const TSCONFIG_EXTENDS_CONDITIONS: [&str; 2] = ["node", "types"];

/// One first-party package: its name, its folder from the root (empty for
/// the root) and its manifest.
pub struct Package {
    pub name: String,
    pub directory: String,
    manifest: Node,
}

/// `discover_js_workspace_packages`.
pub fn discover(files: &Files) -> Vec<Package> {
    let root = files.root();
    let walk_root = WalkRoot::new(root);
    let resolved_root = walk_root.resolved().to_path_buf();
    let mut packages: Vec<Package> = walked_manifests(root, &walk_root)
        .into_iter()
        .filter_map(|directory| {
            let (name, manifest) = read_named(files, &directory, &resolved_root)?;
            Some(Package {
                name,
                directory,
                manifest,
            })
        })
        .collect();
    packages.sort_by(|a, b| {
        length(&b.name)
            .cmp(&length(&a.name))
            .then_with(|| a.name.cmp(&b.name))
            .then_with(|| sort_path(&a.directory).cmp(&sort_path(&b.directory)))
    });
    packages
}

/// The tail of a package folder's path, as `as_posix()` of its whole path
/// sorts after the root's common part.
fn sort_path(directory: &str) -> String {
    if directory.is_empty() {
        String::new()
    } else {
        format!("{SLASH}{directory}")
    }
}

/// Each folder, from the root, of the walk that lists a `package.json`
/// that is no folder.
fn walked_manifests(root: &Path, walk_root: &WalkRoot) -> Vec<String> {
    let enters = |name: &str| !BUILTIN_IGNORED_DIRS.contains(&name);
    let mut found = Vec::new();
    let mut stack: Vec<(PathBuf, String)> = vec![(root.to_path_buf(), String::new())];
    while let Some((folder, directory)) = stack.pop() {
        let Some(listing) = listed(&folder, walk_root, &[DEP_FILE_PACKAGE_JSON], enters) else {
            continue;
        };
        for name in listing.below {
            stack.push((folder.join(&name), joined(&directory, &name)));
        }
        if !listing.files.is_empty() {
            found.push(directory);
        }
    }
    found
}

/// One folder of a walk: the wanted names it lists that are no folder's, and
/// the folders in it the walk enters.
pub(super) struct Listing {
    pub(super) files: Vec<String>,
    pub(super) below: Vec<String>,
}

/// `folder` as `walk_tree` lists it, its files those `wanted` names and its
/// folders those `enters` holds for; None for one it cannot list to the end,
/// which `os.walk` passes over whole.
pub(super) fn listed(
    folder: &Path,
    walk_root: &WalkRoot,
    wanted: &[&str],
    enters: impl Fn(&str) -> bool,
) -> Option<Listing> {
    let mut files = Vec::new();
    let mut below = Vec::new();
    for entry in fs::read_dir(folder).ok()? {
        let entry = entry.ok()?;
        let name = entry.file_name();
        // A name that is not UTF-8 is pruned as a folder and is no wanted
        // file's (#3722).
        let Some(name) = name.to_str() else {
            continue;
        };
        let path = entry.path();
        if !fs::metadata(&path).is_ok_and(|found| found.is_dir()) {
            if wanted.contains(&name) {
                files.push(name.to_owned());
            }
            continue;
        }
        // Listed as a folder, a link to one is not entered.
        if !enters(name)
            || is_junction_left_out(&path, walk_root)
            || lstat_kind(&path) == Some(Kind::Link)
        {
            continue;
        }
        below.push(name.to_owned());
    }
    Some(Listing { files, below })
}

/// `_read_workspace_package_name`: a contained manifest that is no link,
/// with the name it gives and its object.
fn read_named(files: &Files, directory: &str, resolved_root: &Path) -> Option<(String, Node)> {
    let path = files.root().join(joined(directory, DEP_FILE_PACKAGE_JSON));
    if lstat_kind(&path) == Some(Kind::Link)
        || !files.is_regular_file(&path)
        || !state::resolve(&path).starts_with(resolved_root)
    {
        return None;
    }
    let manifest = value::parse(&files.read_text(&path)?)?;
    let name = get(&manifest, JS_PACKAGE_NAME_KEY)
        .and_then(text)
        .filter(|name| !name.is_empty())?
        .to_owned();
    members(&manifest)?;
    Some((name, manifest))
}

/// What a request for `specifier` selects among an `exports` map's
/// conditions: the module system's and the importer's own.
pub struct Selecting<'a> {
    pub require: bool,
    pub conditions: &'a BTreeSet<String>,
}

impl Selecting<'_> {
    fn selects(&self, key: &str) -> bool {
        let system: &[&str] = if self.require {
            &JS_REQUIRE_CONDITIONS
        } else {
            &JS_EXPORT_CONDITIONS
        };
        system.contains(&key) || self.conditions.contains(key)
    }
}

/// `_package_subpath`.
fn package_subpath(name: &str, specifier: &str) -> Option<String> {
    if specifier == name {
        return Some(CURRENT.to_owned());
    }
    let rest = specifier.strip_prefix(name)?.strip_prefix(SLASH)?;
    Some(format!("{CURRENT}{SLASH}{rest}"))
}

/// `names_js_workspace_package`: whether `specifier` names a first-party
/// package or a subpath of one, file on disk or not.
pub fn names_package(packages: &[Package], specifier: &str) -> bool {
    packages
        .iter()
        .any(|package| is_named(&package.name, specifier))
}

/// Whether `specifier` names the package called `name` or a subpath of it.
pub(super) fn is_named(name: &str, specifier: &str) -> bool {
    package_subpath(name, specifier).is_some()
}

/// The files a tsconfig's `extends` entry can name in
/// a first-party package, in the order TypeScript asks for them; none when
/// it names no such package.
pub fn configs(packages: &[Package], files: &Files, entry: &str) -> Vec<PathBuf> {
    let Some((package, subpath)) = packages
        .iter()
        .find_map(|package| Some((package, package_subpath(&package.name, entry)?)))
    else {
        return Vec::new();
    };
    let folder = absolute(files, &package.directory);
    config_targets(&package.manifest, &subpath)
        .iter()
        .filter(|target| !holds_surrogate(target) && !target.contains('\0'))
        .map(|target| lexical(&folder.join(target)))
        .filter(|path| *path != folder && path.starts_with(&folder))
        .collect()
}

/// What `subpath` of a package is as a config: its `exports` read as a
/// `require`, else the file itself.
fn config_targets(manifest: &Node, subpath: &str) -> Vec<String> {
    if let Some(exports) = get(manifest, JS_PACKAGE_EXPORTS_KEY) {
        let selecting = Selecting {
            require: true,
            conditions: &TSCONFIG_EXTENDS_CONDITIONS.map(str::to_owned).into(),
        };
        let (mut targets, _) = exports_matches(Some(exports), subpath, &selecting);
        targets.retain(|target| {
            target.starts_with(CURRENT) && target.ends_with(tsconfig::TSCONFIG_EXTENSION)
        });
        return targets;
    }
    let written = if subpath == CURRENT {
        get(manifest, JS_PACKAGE_TSCONFIG_KEY).and_then(text)
    } else {
        Some(subpath)
    };
    let mut targets = Vec::new();
    if let Some(written) = written {
        targets.push(written.to_owned());
        targets.push(format!("{written}{}", tsconfig::TSCONFIG_EXTENSION));
    }
    targets.push(format!(
        "{subpath}{SLASH}{}",
        tsconfig::TSCONFIG_FILENAMES[0]
    ));
    targets
}

/// `resolve_js_workspace_import`: the module path from the root, without
/// its extension, a first-party package maps `specifier` to.
pub fn resolve(
    packages: &[Package],
    files: &Files,
    specifier: &str,
    selecting: &Selecting<'_>,
) -> Option<String> {
    packages.iter().find_map(|package| {
        let subpath = package_subpath(&package.name, specifier)?;
        package_module(package, files, &subpath, selecting)
    })
}

/// `_package_module`.
fn package_module(
    package: &Package,
    files: &Files,
    subpath: &str,
    selecting: &Selecting<'_>,
) -> Option<String> {
    let (targets, claimed) = manifest_targets(&package.manifest, subpath, selecting);
    if let Some(found) = targets
        .iter()
        .find_map(|target| source_module(files, &package.directory, target))
    {
        return Some(found);
    }
    if claimed {
        return None;
    }
    let candidates = if subpath == CURRENT {
        [
            INDEX_STEM.to_owned(),
            format!("{JS_SOURCE_DIR}{SLASH}{INDEX_STEM}"),
        ]
    } else {
        let bare = &subpath[2..];
        [bare.to_owned(), format!("{JS_SOURCE_DIR}{SLASH}{bare}")]
    };
    candidates
        .iter()
        .find_map(|candidate| source_module(files, &package.directory, candidate))
}

/// `_manifest_targets`: every file the manifest says `subpath` names, and
/// whether it claims the subpath.
fn manifest_targets(
    manifest: &Node,
    subpath: &str,
    selecting: &Selecting<'_>,
) -> (Vec<String>, bool) {
    let exports = get(manifest, JS_PACKAGE_EXPORTS_KEY);
    let (mut paths, matched) = exports_matches(exports, subpath, selecting);
    let claimed = matched || exports.is_some();
    if !claimed && subpath == CURRENT {
        paths.extend(
            JS_PACKAGE_ENTRY_KEYS
                .iter()
                .filter_map(|key| get(manifest, key).and_then(text))
                .map(str::to_owned),
        );
    }
    (paths, claimed)
}

/// `_is_root_only`: an object none of whose keys is a subpath.
fn is_root_only(exports: &Node) -> bool {
    matches!(exports, Node::Object(written)
        if !written.iter().any(|(key, _)| key.as_deref().is_some_and(|key| key.starts_with(CURRENT))))
}

/// How an `exports` key matches a subpath (`_KeyMatch`).
struct KeyMatch<'a> {
    exact: bool,
    prefix: usize,
    length: usize,
    value: &'a Node,
    star: Option<&'a str>,
}

/// `_exports_matches`.
fn exports_matches(
    exports: Option<&Node>,
    subpath: &str,
    selecting: &Selecting<'_>,
) -> (Vec<String>, bool) {
    let Some(exports) = exports else {
        return (Vec::new(), false);
    };
    if matches!(exports, Node::Str(_)) || is_root_only(exports) {
        let root = subpath == CURRENT;
        let paths = if root {
            leaf_targets(exports, selecting)
        } else {
            Vec::new()
        };
        return (paths, root);
    }
    let Some(written) = members(exports) else {
        return (Vec::new(), false);
    };
    // The best match wins alone: no two keys rank alike (`_exports_matches`).
    let Some(best) = written
        .into_iter()
        .filter_map(|(key, value)| key_match(key, value, subpath))
        .max_by_key(|found| (found.exact, found.prefix, found.length))
    else {
        return (Vec::new(), false);
    };
    let mut paths = leaf_targets(best.value, selecting);
    if let Some(star) = best.star {
        for target in &mut paths {
            *target = target.replace(JS_EXPORTS_WILDCARD, star);
        }
    }
    (paths, true)
}

/// `_key_match`.
fn key_match<'a>(key: &'a str, value: &'a Node, subpath: &'a str) -> Option<KeyMatch<'a>> {
    if key == subpath {
        return Some(KeyMatch {
            exact: true,
            prefix: length(key),
            length: length(key),
            value,
            star: None,
        });
    }
    let (prefix, suffix) = key.split_once(JS_EXPORTS_WILDCARD)?;
    if !(subpath.starts_with(prefix)
        && subpath.ends_with(suffix)
        && length(subpath) >= length(prefix) + length(suffix))
    {
        return None;
    }
    // `subpath[len(prefix) : len(subpath) - len(suffix) or None]`: an end
    // of zero is no end.
    let end = if subpath.len() == suffix.len() {
        subpath.len()
    } else {
        subpath.len() - suffix.len()
    };
    Some(KeyMatch {
        exact: false,
        prefix: length(prefix),
        length: length(key),
        value,
        star: Some(subpath.get(prefix.len()..end).unwrap_or_default()),
    })
}

/// One level of `leaf_targets`' walk (`_LeafFrame`).
struct LeafFrame<'a> {
    values: Vec<&'a Node>,
    next: usize,
    first_only: bool,
    found: Vec<String>,
}

/// `_leaf_targets`: the strings `value` names, in order, a list's from each
/// of its items and a conditions object's from the first selected key
/// offering any.
fn leaf_targets(value: &Node, selecting: &Selecting<'_>) -> Vec<String> {
    let mut stack = vec![LeafFrame {
        values: vec![value],
        next: 0,
        first_only: false,
        found: Vec::new(),
    }];
    while let Some(frame) = stack.last_mut() {
        let inner = if frame.first_only && !frame.found.is_empty() {
            None
        } else {
            frame.values.get(frame.next).copied()
        };
        let Some(inner) = inner else {
            let done = stack.pop().map(|frame| frame.found).unwrap_or_default();
            match stack.last_mut() {
                Some(parent) => parent.found.extend(done),
                None => return done,
            }
            continue;
        };
        frame.next += 1;
        let (values, first_only) = match inner {
            Node::Str(Some(target)) => {
                frame.found.push(target.clone());
                continue;
            }
            Node::Object(_) => (
                members(inner)
                    .unwrap_or_default()
                    .into_iter()
                    .filter(|(key, _)| selecting.selects(key))
                    .map(|(_, target)| target)
                    .collect(),
                true,
            ),
            Node::Array(items) => (items.iter().collect(), false),
            _ => continue,
        };
        stack.push(LeafFrame {
            values,
            next: 0,
            first_only,
            found: Vec::new(),
        });
    }
    Vec::new()
}

/// `_source_module`: the module path from the root a target of the package
/// in `directory` names.
fn source_module(files: &Files, directory: &str, target: &str) -> Option<String> {
    let relative = within_package(target)?;
    source_candidates(&relative)
        .into_iter()
        .find_map(|candidate| {
            let base = pure(&joined(directory, &candidate));
            if !under_root(files, &base) {
                // `_repo_relative` refuses it: on Windows a drive-prefixed
                // target (`C:/x`) replaces the root when joined. Refused
                // before any probe, so no folder outside the root is read.
                return None;
            }
            if has_source_file(files, &base) {
                return Some(base);
            }
            let index = joined(&base, INDEX_STEM);
            (files.is_dir(&absolute(files, &base)) && has_source_file(files, &index))
                .then_some(index)
        })
        .map(|found| {
            if found.is_empty() {
                CURRENT.to_owned()
            } else {
                found
            }
        })
}

/// A path from the root, under the root.
fn absolute(files: &Files, path: &str) -> PathBuf {
    if path.is_empty() {
        files.root().to_path_buf()
    } else {
        files.root().join(path)
    }
}

/// Whether `path` joined to the root stays under it, part by part as
/// `Path.relative_to` compares them.
fn under_root(files: &Files, path: &str) -> bool {
    absolute(files, path).starts_with(files.root())
}

/// `_within_package`: the target as a path inside the package, its module
/// extension dropped; None for one that leaves it.
fn within_package(target: &str) -> Option<String> {
    let mut relative = target;
    let prefix = format!("{CURRENT}{SLASH}");
    while let Some(rest) = relative.strip_prefix(prefix.as_str()) {
        relative = rest;
    }
    let relative = normpath(relative);
    if relative.starts_with(SLASH)
        || relative == CURRENT
        || relative == PARENT
        || relative.starts_with(&format!("{PARENT}{SLASH}"))
    {
        return None;
    }
    let stem = MODULE_EXTENSIONS
        .iter()
        .find_map(|ext| relative.strip_suffix(ext))
        .unwrap_or(&relative);
    Some(stem.to_owned())
}

/// `_source_candidates`.
fn source_candidates(relative: &str) -> Vec<String> {
    let mut candidates = vec![relative.to_owned()];
    let (head, tail) = relative.split_once(SLASH).unwrap_or((relative, ""));
    if JS_BUILD_OUTPUT_DIRS.contains(&head) && !tail.is_empty() {
        candidates.push(tail.to_owned());
        candidates.push(format!("{JS_SOURCE_DIR}{SLASH}{tail}"));
    }
    candidates.retain(|candidate| {
        !candidate
            .split(SLASH)
            .any(|part| BUILTIN_IGNORED_DIRS.contains(&part))
    });
    candidates
}

/// `_has_source_file`: whether the folder of `base` holds a name that is
/// `base`'s with a module extension, its case exactly; never for a path
/// that is not UTF-8.
fn has_source_file(files: &Files, base: &str) -> bool {
    let path = absolute(files, base);
    if holds_surrogate(base) || path.to_str().is_none() {
        return false;
    }
    let (Some(folder), Some(name)) = (path.parent(), path.file_name().and_then(|n| n.to_str()))
    else {
        return false;
    };
    let Some(names) = files.names(folder) else {
        return false;
    };
    MODULE_EXTENSIONS
        .iter()
        .any(|ext| names.contains(&format!("{name}{ext}")))
}

/// The folder each package was read from, by its path from the root, and
/// its name, for the hand-off's lines.
pub fn folders(packages: &[Package]) -> Vec<(&str, String)> {
    packages
        .iter()
        .map(|package| {
            let folder = if package.directory.is_empty() {
                CURRENT.to_owned()
            } else {
                package.directory.clone()
            };
            (package.name.as_str(), folder)
        })
        .collect()
}
