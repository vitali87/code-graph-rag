//! The tsconfig and jsconfig files module resolution reads, and what it
//! reads of each (`_find_tsconfig_files`, `_load_tsconfig_rules` and the
//! loaders beside them in `codebase_rag/parsers/import_processor.py`).
//!
//! - **Found** at the root and one and two folders down, the root first,
//!   then each folder of the first level, then each of the second, each
//!   level's folders sorted, links to folders followed, `TS_ALIAS_SKIP_DIRS`,
//!   dot folders and names that are not UTF-8 passed over, and in each
//!   folder `tsconfig.json`, `tsconfig.base.json` and `jsconfig.json` in
//!   that order. A folder that cannot be listed holds none.
//! - **Read** as JSONC: as JSON first, then with comments and trailing
//!   commas stripped (`jsonc`); one that is no object reads as none.
//! - **Each file's `paths`**, its own alone, each target behind the file's
//!   folder and its own string `baseUrl`; a pattern with `*` only at its
//!   end and a target holding one is a wildcard, one with no `*` exact.
//! - **The first file found in a folder governs it**, by the folder's path:
//!   its `baseUrl` and `customConditions` are read, each its own or, where
//!   it sets none (a `baseUrl` that is not a string set none), the first
//!   the files it `extends` give, last entry first. Only relative entries
//!   are followed, a missing one as itself with `.json` added, only inside
//!   the root, never one naming the root of the file system or holding a
//!   lone surrogate, and never one already on the way down the chain.

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use super::files::Files;
use super::jsonc;
use super::paths::{from_root, holds_surrogate, lexical, CURRENT, SLASH};
use super::value::{get, is_full_object, is_object, members, text};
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
pub const TS_CUSTOM_CONDITIONS_KEY: &str = "customConditions";
/// `cs.TSCONFIG_EXTENSION`: what a missing `extends` target is tried with.
pub const TSCONFIG_EXTENSION: &str = ".json";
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
/// from the root (the folder empty at the root, else ending in `/`), its
/// own aliases, whether it governs its folder, and, when it does, the
/// `baseUrl` (a path prefix from the root) and `customConditions` of its
/// chain.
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
/// resolution reads of it.
pub fn load(files: &Files) -> Vec<Rules> {
    let root = files.root();
    let loader = Loader {
        files,
        loaded: RefCell::default(),
        base_url_cache: RefCell::default(),
        conditions_cache: RefCell::default(),
    };
    let mut governed = HashSet::new();
    find(files)
        .into_iter()
        .filter_map(|cfg| {
            let directory = directory_prefix(&cfg, root)?;
            let governs = governed.insert(directory.clone());
            loader.rules(&cfg, directory, governs)
        })
        .collect()
}

/// `_find_tsconfig_files`.
fn find(files: &Files) -> Vec<PathBuf> {
    let root = files.root();
    let level_one = child_dirs(root);
    let mut search = vec![root.to_path_buf()];
    search.extend(level_one.iter().cloned());
    for child in &level_one {
        search.extend(child_dirs(child));
    }
    search
        .iter()
        .flat_map(|folder| TSCONFIG_FILENAMES.iter().map(move |name| folder.join(name)))
        .filter(|candidate| files.is_regular_file(candidate))
        .collect()
}

/// `_child_dirs`: the folders `path` holds worth searching, sorted as
/// `sorted` sorts paths (by name, Windows' with its case folded).
fn child_dirs(path: &Path) -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir(path) else {
        return Vec::new();
    };
    let mut found: Vec<(String, PathBuf)> = Vec::new();
    for entry in entries {
        let Ok(entry) = entry else {
            return Vec::new();
        };
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        if TS_ALIAS_SKIP_DIRS.contains(&name) || name.starts_with(CURRENT) {
            continue;
        }
        let child = path.join(name);
        if fs::metadata(&child).is_ok_and(|found| found.is_dir()) {
            found.push((sort_key(name), child));
        }
    }
    found.sort();
    found.into_iter().map(|(_, child)| child).collect()
}

#[cfg(windows)]
fn sort_key(name: &str) -> String {
    name.to_lowercase()
}

#[cfg(not(windows))]
fn sort_key(name: &str) -> String {
    name.to_owned()
}

/// `_tsconfig_dir_prefix`: the folder of `cfg` as a path prefix from the
/// root, empty at the root; None for one outside it.
fn directory_prefix(cfg: &Path, root: &Path) -> Option<String> {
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

/// `_parse_tsconfig_aliases`.
fn aliases(data: &Node, directory: &str) -> Vec<Alias> {
    let Some(options) = get(data, TS_COMPILER_OPTIONS_KEY).filter(|options| is_object(options))
    else {
        return Vec::new();
    };
    let Some(paths) = get(options, TS_PATHS_KEY).and_then(members) else {
        return Vec::new();
    };
    let base = base_prefix(options);
    let mut found = Vec::new();
    for (pattern, targets) in paths {
        let Node::Array(targets) = targets else {
            continue;
        };
        let Some(target) = targets.first().and_then(text) else {
            continue;
        };
        if let (Some(prefix), Some(star)) = (pattern.strip_suffix(GLOB_ALL), target.find(GLOB_ALL))
        {
            found.push(Alias {
                prefix: prefix.to_owned(),
                target: format!("{directory}{base}{}", &target[..star]),
                wildcard: true,
            });
        } else if !pattern.contains(GLOB_ALL) {
            found.push(Alias {
                prefix: pattern.to_owned(),
                target: format!("{directory}{base}{target}"),
                wildcard: false,
            });
        }
    }
    found
}

/// What the files' chains read, each file read once.
struct Loader<'f> {
    files: &'f Files,
    loaded: RefCell<HashMap<PathBuf, Option<Rc<Node>>>>,
    base_url_cache: RefCell<HashMap<PathBuf, Option<String>>>,
    conditions_cache: RefCell<HashMap<PathBuf, Option<BTreeSet<String>>>>,
}

impl Loader<'_> {
    /// `_load_jsonc`: the object `cfg` holds, read as JSON, else as JSONC;
    /// None for one that cannot be read or is no object.
    fn load(&self, cfg: &Path) -> Option<Rc<Node>> {
        if let Some(found) = self.loaded.borrow().get(cfg) {
            return found.clone();
        }
        let read = self
            .files
            .read_text(cfg)
            .and_then(|text| jsonc::object(&text))
            .map(Rc::new);
        self.loaded
            .borrow_mut()
            .insert(cfg.to_path_buf(), read.clone());
        read
    }

    /// `load`, for a file `bool()` holds: one holding a member.
    fn load_full(&self, cfg: &Path) -> Option<Rc<Node>> {
        self.load(cfg).filter(|data| is_full_object(data))
    }

    /// `_tsconfig_extends`: the files inside the root `cfg` extends, its
    /// last entry first.
    fn extends(&self, data: &Node, cfg: &Path) -> Vec<PathBuf> {
        let root = self.files.root();
        let entries: Vec<&Node> = match get(data, TS_EXTENDS_KEY) {
            Some(Node::Array(entries)) => entries.iter().collect(),
            Some(entry) => vec![entry],
            None => Vec::new(),
        };
        let Some(folder) = cfg.parent() else {
            return Vec::new();
        };
        let mut found = Vec::new();
        for entry in entries.into_iter().rev().filter_map(text) {
            if !entry.starts_with(CURRENT) || holds_surrogate(entry) || entry.contains('\0') {
                continue;
            }
            let mut target = lexical(&folder.join(entry));
            if !self.files.is_regular_file(&target) {
                let Some(name) = target.file_name() else {
                    continue;
                };
                let mut named = name.to_os_string();
                named.push(TSCONFIG_EXTENSION);
                target.set_file_name(named);
            }
            if self.files.is_regular_file(&target) && target.starts_with(root) {
                found.push(target);
            }
        }
        found
    }

    /// Own `baseUrl` declared directly in `cfg`, if any.
    fn own_base_url(&self, cfg: &Path, data: &Node) -> Option<String> {
        let options = get(data, TS_COMPILER_OPTIONS_KEY).filter(|options| is_object(options))?;
        declared_base_url(options)?;
        let directory = directory_prefix(cfg, self.files.root())?;
        Some(format!("{directory}{}", base_prefix(options)))
    }

    /// Own `customConditions` declared directly in `cfg`, if any.
    fn own_custom_conditions(&self, _cfg: &Path, data: &Node) -> Option<BTreeSet<String>> {
        let declared = get(data, TS_COMPILER_OPTIONS_KEY)
            .filter(|options| is_object(options))
            .and_then(|options| get(options, TS_CUSTOM_CONDITIONS_KEY));
        match declared {
            Some(Node::Array(items)) => {
                Some(items.iter().filter_map(text).map(str::to_owned).collect())
            }
            _ => None,
        }
    }

    /// Iterative depth-first `extends` traversal (last-entry-first) with
    /// active-path cycle detection and memoization of path-independent results
    /// (any result whose search never hit the frame or an ancestor above it).
    fn resolve_option<T: Clone>(
        &self,
        start: &Path,
        own: fn(&Self, &Path, &Node) -> Option<T>,
        cache: &RefCell<HashMap<PathBuf, Option<T>>>,
    ) -> Option<T> {
        struct Frame {
            path: PathBuf,
            parents: Vec<PathBuf>,
            next: usize,
            low_cycle: usize,
        }

        if let Some(cached) = cache.borrow().get(start) {
            return cached.clone();
        }
        let Some(root_data) = self.load_full(start) else {
            cache.borrow_mut().insert(start.to_path_buf(), None);
            return None;
        };
        if let Some(found) = own(self, start, &root_data) {
            cache
                .borrow_mut()
                .insert(start.to_path_buf(), Some(found.clone()));
            return Some(found);
        }
        let mut active: HashMap<PathBuf, usize> = HashMap::new();
        let mut stack: Vec<Frame> = vec![Frame {
            path: start.to_path_buf(),
            parents: self.extends(&root_data, start),
            next: 0,
            low_cycle: usize::MAX,
        }];
        active.insert(start.to_path_buf(), 0);

        let mut returned: Option<(Option<T>, usize, usize)> = None;
        loop {
            if let Some((result, child_low, child_depth)) = returned.take() {
                let Some(top) = stack.last_mut() else {
                    return result;
                };
                if child_low < child_depth {
                    top.low_cycle = top.low_cycle.min(child_low);
                }
                if let Some(found) = result {
                    let frame = stack.pop().expect("top frame exists");
                    let depth = stack.len();
                    active.remove(&frame.path);
                    if frame.low_cycle > depth {
                        cache.borrow_mut().insert(frame.path, Some(found.clone()));
                    }
                    returned = Some((Some(found), frame.low_cycle, depth));
                    continue;
                }
            }

            let Some(top) = stack.last_mut() else {
                return None;
            };
            if top.next >= top.parents.len() {
                let frame = stack.pop().expect("top frame exists");
                let depth = stack.len();
                active.remove(&frame.path);
                if frame.low_cycle > depth {
                    cache.borrow_mut().insert(frame.path, None);
                }
                returned = Some((None, frame.low_cycle, depth));
                continue;
            }
            let parent = top.parents[top.next].clone();
            top.next += 1;

            if let Some(&anc_depth) = active.get(&parent) {
                top.low_cycle = top.low_cycle.min(anc_depth);
                continue;
            }
            let cached = cache.borrow().get(&parent).cloned();
            if let Some(cached) = cached {
                if let Some(found) = cached {
                    let frame = stack.pop().expect("top frame exists");
                    let depth = stack.len();
                    active.remove(&frame.path);
                    if frame.low_cycle > depth {
                        cache.borrow_mut().insert(frame.path, Some(found.clone()));
                    }
                    returned = Some((Some(found), frame.low_cycle, depth));
                }
                continue;
            }
            let Some(data) = self.load_full(&parent) else {
                cache.borrow_mut().insert(parent, None);
                continue;
            };
            if let Some(found) = own(self, &parent, &data) {
                cache.borrow_mut().insert(parent, Some(found.clone()));
                let frame = stack.pop().expect("top frame exists");
                let depth = stack.len();
                active.remove(&frame.path);
                if frame.low_cycle > depth {
                    cache.borrow_mut().insert(frame.path, Some(found.clone()));
                }
                returned = Some((Some(found), frame.low_cycle, depth));
                continue;
            }
            let parents = self.extends(&data, &parent);
            let depth = stack.len();
            active.insert(parent.clone(), depth);
            stack.push(Frame {
                path: parent,
                parents,
                next: 0,
                low_cycle: usize::MAX,
            });
        }
    }

    /// `_tsconfig_base_url`.
    fn base_url(&self, cfg: &Path) -> Option<String> {
        self.resolve_option(cfg, Self::own_base_url, &self.base_url_cache)
    }

    /// `_tsconfig_custom_conditions`.
    fn custom_conditions(&self, cfg: &Path) -> Option<BTreeSet<String>> {
        self.resolve_option(cfg, Self::own_custom_conditions, &self.conditions_cache)
    }

    /// `_tsconfig_rules`: a file that governs no folder has its chain left
    /// unread.
    fn rules(&self, cfg: &Path, directory: String, governs: bool) -> Option<Rules> {
        let path = from_root(cfg, self.files.root())?;
        let data = self.load_full(cfg);
        let base_url = governs.then(|| self.base_url(cfg)).flatten();
        let custom_conditions = governs
            .then(|| self.custom_conditions(cfg))
            .flatten()
            .unwrap_or_default();
        let aliases = data
            .map(|data| aliases(&data, &directory))
            .unwrap_or_default();
        Some(Rules {
            path,
            directory,
            aliases,
            governs,
            base_url,
            custom_conditions,
        })
    }
}
