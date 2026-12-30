//! The tsconfig and jsconfig files module resolution reads, and what it
//! reads of each. Python asks for them here too
//! (`codebase_rag/parsers/js_configs.py`).
//!
//! - **Found** at any depth by a walk of its own as `walk_tree` makes it,
//!   each folder before those in it, those in name order, a folder link not
//!   followed, `TS_ALIAS_SKIP_DIRS`, dot folders and names that are not UTF-8
//!   passed over, and in each folder `tsconfig.json`, `tsconfig.base.json`
//!   and `jsconfig.json` in that order; last, those of the folders that
//!   cannot be listed. One a link takes out of the root is none.
//! - **Read** as JSONC: as JSON first, then with comments and trailing
//!   commas stripped (`jsonc`); one that is no object reads as none.
//! - **Options**: each file's `baseUrl`, `customConditions` and `paths`, each
//!   its own or, where it sets none (a `baseUrl` that is not a string set
//!   none), the first the files it `extends` give (`chains`).
//! - **`paths`**, each target behind the `baseUrl` that applies, else behind
//!   the folder of the file that declares the table; a pattern with `*` only
//!   at its end and a target holding one is a wildcard, one with no `*` exact.
//! - **The first file found in a folder governs it**, by the folder's path.
//! - **Vite configs**, found by the same walk, add their aliases (`vite`).

use std::collections::{BTreeSet, HashSet};
use std::path::{Path, PathBuf};
use std::rc::Rc;

use super::chains::{Learnt, Options, Reader};
use super::files::Files;
use super::paths::{from_root, CURRENT, SLASH};
use super::value::{get, is_object, members, text};
use super::vite::{self, VITE_CONFIG_FILENAMES};
use super::workspace::{self, Package};
use crate::engine::ignore::BUILTIN_IGNORED_DIRS;
use crate::engine::lstat::WalkRoot;
use crate::engine::state::json::Node;

/// `cs.TSCONFIG_FILENAMES`, in the order each folder is asked for them.
pub const TSCONFIG_FILENAMES: [&str; 3] = ["tsconfig.json", "tsconfig.base.json", "jsconfig.json"];
/// `cs.TS_ALIAS_SKIP_DIRS`.
pub const TS_ALIAS_SKIP_DIRS: [&str; 5] = [".git", "build", "dist", "node_modules", "out"];
/// `cs.TS_COMPILER_OPTIONS_KEY` and the options read under it.
pub const TS_COMPILER_OPTIONS_KEY: &str = "compilerOptions";
pub const TS_PATHS_KEY: &str = "paths";
pub const TS_BASE_URL_KEY: &str = "baseUrl";
pub const TS_EXTENDS_KEY: &str = "extends";
/// Conditions a config adds to the `exports` keys it selects (#2935).
const TS_CUSTOM_CONDITIONS_KEY: &str = "customConditions";
/// `cs.TSCONFIG_EXTENSION`: what a missing `extends` target is tried with.
pub const TSCONFIG_EXTENSION: &str = ".json";
/// `cs.TSCONFIG_EXTENDS_VISIT_BUDGET`: how many configs the `extends` chains
/// of one reading visit at most, and packages they look up.
pub const TSCONFIG_EXTENDS_VISIT_BUDGET: usize = 10_000;
/// `cs.GLOB_ALL`: a `paths` pattern's and target's wildcard.
pub const GLOB_ALL: char = '*';

/// One `paths` alias: what a specifier starts with (a wildcard) or is (an
/// exact one), and the target from the root it stands for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Alias {
    pub prefix: String,
    pub target: String,
    pub wildcard: bool,
}

/// One file as resolution reads it (`TsconfigRules`): its path and folder
/// from the root (the folder empty at the root, else ending in `/`), whether
/// it governs its folder, and the options its chain gives: its aliases, its
/// `baseUrl` (a path prefix from the root) and its `customConditions`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rules {
    pub path: String,
    pub directory: String,
    pub aliases: Vec<Alias>,
    pub governs: bool,
    pub base_url: Option<String>,
    pub custom_conditions: BTreeSet<String>,
}

/// Every file found under the files' root, in the order found, with what
/// resolution reads of it; `packages` are the project's own.
pub fn load(files: &Files, packages: &[Package]) -> Vec<Rules> {
    let mut reader = Reader::new(files, Some(packages), TSCONFIG_EXTENDS_VISIT_BUDGET);
    rules(&mut reader, files, &find(files))
}

/// `load`, following `budget` entries at most, with what a sync has to know
/// of the reading; the project's packages are looked for when an entry names
/// one.
pub fn read(files: &Files, budget: usize) -> (Vec<Rules>, Learnt) {
    let mut reader = Reader::new(files, None, budget);
    let candidates = find(files);
    let rules = rules(&mut reader, files, &candidates);
    (rules, reader.learnt(&candidates))
}

/// Every config TypeScript reads for `configs` (`Reader::inputs`).
pub fn inputs(files: &Files, budget: usize, configs: Vec<PathBuf>) -> BTreeSet<PathBuf> {
    Reader::new(files, None, budget).inputs(configs)
}

fn rules(reader: &mut Reader, files: &Files, candidates: &[PathBuf]) -> Vec<Rules> {
    let root = files.root();
    let mut governed = HashSet::new();
    let mut configs = Vec::new();
    for cfg in candidates.iter().filter(|path| !is_vite_config(path)) {
        if !reader.probe(cfg).found {
            continue;
        }
        let (Some(directory), Some(path)) = (directory_prefix(cfg, root), from_root(cfg, root))
        else {
            continue;
        };
        let options = reader.options(cfg);
        configs.push(Rules {
            path,
            governs: governed.insert(directory.clone()),
            directory,
            aliases: options.paths.as_deref().map_or_else(Vec::new, |paths| {
                aliases(paths, options.base_url.as_deref())
            }),
            base_url: options.base_url,
            custom_conditions: options
                .custom_conditions
                .map_or_else(BTreeSet::new, |held| (*held).clone()),
        });
    }
    vite::with_aliases(configs, candidates, files, reader)
}

/// Whether the config at `path` is one of Vite's.
pub(super) fn is_vite_config(path: &Path) -> bool {
    path.file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| VITE_CONFIG_FILENAMES.contains(&name))
}

/// `_is_js_resolution_config`: whether a rule is read from the file at `key`,
/// from the root, by its name and place alone.
pub(super) fn is_found_by_name(key: &str) -> bool {
    let (folders, name) = key.rsplit_once(SLASH).unwrap_or(("", key));
    let mut folders = folders.split(SLASH).filter(|folder| !folder.is_empty());
    if name == workspace::DEP_FILE_PACKAGE_JSON {
        return !folders.any(|folder| BUILTIN_IGNORED_DIRS.contains(&folder));
    }
    (TSCONFIG_FILENAMES.contains(&name) || VITE_CONFIG_FILENAMES.contains(&name))
        && folders.all(enters)
}

/// `_is_tsconfig_folder`, a name that is not UTF-8 passed over before.
fn enters(name: &str) -> bool {
    !TS_ALIAS_SKIP_DIRS.contains(&name) && !name.starts_with(CURRENT)
}

/// `_resolution_config_candidates`: every tsconfig, jsconfig and Vite config
/// the walk lists, whatever it is, and each a folder it cannot list may hold.
fn find(files: &Files) -> Vec<PathBuf> {
    let walk_root = WalkRoot::new(files.root());
    let names = [&TSCONFIG_FILENAMES[..], &VITE_CONFIG_FILENAMES[..]].concat();
    let mut found = Vec::new();
    let mut unlisted: Vec<PathBuf> = Vec::new();
    let mut stack = vec![files.root().to_path_buf()];
    while let Some(folder) = stack.pop() {
        let Some(mut listing) = workspace::listed(&folder, &walk_root, &names, enters) else {
            unlisted.push(folder);
            continue;
        };
        found.extend(
            names
                .iter()
                .filter(|name| listing.files.iter().any(|file| file == *name))
                .map(|name| folder.join(name)),
        );
        // The last pushed is the next read.
        listing.below.sort_by(|a, b| b.cmp(a));
        stack.extend(listing.below.iter().map(|name| folder.join(name)));
    }
    unlisted.sort_by(|a, b| a.as_os_str().cmp(b.as_os_str()));
    for folder in unlisted {
        found.extend(names.iter().map(|name| folder.join(name)));
    }
    found
}

/// `_tsconfig_dir_prefix`: the folder of `cfg` as a path prefix from the
/// root, empty at the root; None for one outside it.
pub(super) fn directory_prefix(cfg: &Path, root: &Path) -> Option<String> {
    let folder = from_root(cfg.parent()?, root)?;
    Some(if folder.is_empty() {
        folder
    } else {
        format!("{folder}{SLASH}")
    })
}

/// `_declared_base_url`: a `baseUrl` tsc reads, a str holding text.
fn declared_base_url(options: &Node) -> Option<&str> {
    get(options, TS_BASE_URL_KEY)
        .and_then(text)
        .filter(|base| !base.is_empty())
}

/// `_tsconfig_base_prefix`: the options' own `baseUrl` as a path prefix from
/// their file's folder, empty for the folder itself.
fn base_prefix(options: &Node) -> String {
    let base = declared_base_url(options)
        .unwrap_or(CURRENT)
        .trim_matches(SLASH);
    if base.is_empty() || base == CURRENT {
        String::new()
    } else {
        format!("{base}{SLASH}")
    }
}

/// A `paths` table as it is declared: each pattern and its first target, the
/// folder of the file declaring it, as a path prefix from the root, and
/// whether that file writes a `baseUrl` tsc refuses (`_DeclaredPaths`).
pub(super) struct DeclaredPaths {
    entries: Vec<(String, String)>,
    directory: String,
    refused_base: bool,
}

/// `_tsconfig_aliases`.
fn aliases(paths: &DeclaredPaths, base_url: Option<&str>) -> Vec<Alias> {
    let base = base_url
        .filter(|_| !paths.refused_base)
        .unwrap_or(&paths.directory);
    paths
        .entries
        .iter()
        .filter_map(|(pattern, target)| alias(pattern, target, base))
        .collect()
}

/// `_tsconfig_alias`.
fn alias(pattern: &str, target: &str, base: &str) -> Option<Alias> {
    if let (Some(prefix), Some(star)) = (pattern.strip_suffix(GLOB_ALL), target.find(GLOB_ALL)) {
        return Some(Alias {
            prefix: prefix.to_owned(),
            target: format!("{base}{}", &target[..star]),
            wildcard: true,
        });
    }
    (!pattern.contains(GLOB_ALL)).then(|| Alias {
        prefix: pattern.to_owned(),
        target: format!("{base}{target}"),
        wildcard: false,
    })
}

/// The options object `data` holds, if any.
fn compiler_options(data: &Node) -> Option<&Node> {
    get(data, TS_COMPILER_OPTIONS_KEY).filter(|options| is_object(options))
}

/// `_own_options`: the options `cfg` sets itself, whose object is `data`.
pub(super) fn own_options(cfg: &Path, data: &Node, root: &Path) -> Options {
    let (Some(options), Some(directory)) = (compiler_options(data), directory_prefix(cfg, root))
    else {
        return Options::default();
    };
    let base_url =
        declared_base_url(options).map(|_| format!("{directory}{}", base_prefix(options)));
    let custom_conditions = match get(options, TS_CUSTOM_CONDITIONS_KEY) {
        Some(Node::Array(items)) => Some(Rc::new(
            items.iter().filter_map(text).map(str::to_owned).collect(),
        )),
        _ => None,
    };
    let paths = get(options, TS_PATHS_KEY).and_then(members).map(|table| {
        Rc::new(DeclaredPaths {
            entries: table.into_iter().filter_map(first_target).collect(),
            directory,
            refused_base: base_url.is_none() && get(options, TS_BASE_URL_KEY).is_some(),
        })
    });
    Options {
        base_url,
        custom_conditions,
        paths,
    }
}

/// A pattern of a `paths` table and the first of its targets, a list holding
/// a str first.
fn first_target((pattern, targets): (&str, &Node)) -> Option<(String, String)> {
    let Node::Array(targets) = targets else {
        return None;
    };
    let target = targets.first().and_then(text)?;
    Some((pattern.to_owned(), target.to_owned()))
}
