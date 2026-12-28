//! The tsconfig and jsconfig files module resolution reads, and what it
//! reads of each (`_find_tsconfig_files`, `_load_tsconfig_rules` and the
//! loaders beside them in `codebase_rag/parsers/import_processor.py`).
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
//!   none), the first the files it `extends` give, last entry first, and
//!   replaced whole, never merged. A relative entry is followed only inside
//!   the root, a missing one as itself with `.json` added, never one naming
//!   the root of the file system or holding a lone surrogate, and never one
//!   already on the way down the chain; any other names a config of a package
//!   of the project's (`workspace::configs`) or nothing.
//! - **`paths`**, each target behind the `baseUrl` that applies, else behind
//!   the folder of the file that declares the table; a pattern with `*` only
//!   at its end and a target holding one is a wildcard, one with no `*` exact.
//! - **The first file found in a folder governs it**, by the folder's path.
//! - **Vite configs**, found by the same walk, add their aliases (`vite`).

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::rc::Rc;

use super::files::Files;
use super::jsonc;
use super::paths::{from_root, holds_surrogate, lexical, CURRENT, SLASH};
use super::value::{get, is_full_object, is_object, members, text};
use super::vite::{self, VITE_CONFIG_FILENAMES};
use super::workspace::{self, Package};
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
pub const TS_CUSTOM_CONDITIONS_KEY: &str = "customConditions";
/// `cs.TSCONFIG_EXTENSION`: what a missing `extends` target is tried with.
pub const TSCONFIG_EXTENSION: &str = ".json";
/// `cs.TSCONFIG_EXTENDS_VISIT_BUDGET`: how many `extends` entries naming a
/// package are looked up at most, each reading its manifest's `exports`.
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
    let root = files.root();
    let loader = Loader {
        files,
        packages,
        loaded: RefCell::default(),
        package_bases: RefCell::default(),
        base_url_cache: RefCell::default(),
        conditions_cache: RefCell::default(),
        paths_cache: RefCell::default(),
    };
    let mut governed = HashSet::new();
    let (tsconfigs, vites): (Vec<PathBuf>, Vec<PathBuf>) =
        find(files).into_iter().partition(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| TSCONFIG_FILENAMES.contains(&name))
        });
    let configs = tsconfigs
        .into_iter()
        .filter_map(|cfg| {
            let directory = directory_prefix(&cfg, root)?;
            let governs = governed.insert(directory.clone());
            loader.rules(&cfg, directory, governs)
        })
        .collect();
    vite::with_aliases(configs, &vites, files)
}

/// `_is_tsconfig_folder`, a name that is not UTF-8 passed over before.
fn enters(name: &str) -> bool {
    !TS_ALIAS_SKIP_DIRS.contains(&name) && !name.starts_with(CURRENT)
}

/// `_resolution_config_candidates`: every tsconfig, jsconfig and Vite config
/// that is a file inside the root.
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
    found.retain(|candidate| files.is_file_inside(candidate));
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
struct DeclaredPaths {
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

/// What the files' chains read, each file read once.
struct Loader<'f> {
    files: &'f Files,
    packages: &'f [Package],
    loaded: RefCell<HashMap<PathBuf, Option<Rc<Node>>>>,
    package_bases: RefCell<HashMap<String, Vec<PathBuf>>>,
    base_url_cache: RefCell<HashMap<PathBuf, Option<String>>>,
    conditions_cache: RefCell<HashMap<PathBuf, Option<BTreeSet<String>>>>,
    paths_cache: RefCell<HashMap<PathBuf, Option<Rc<DeclaredPaths>>>>,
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

    /// The files inside the root `cfg` extends, its last entry first
    /// (`_ConfigReader._extends`).
    fn extends(&self, data: &Node, cfg: &Path) -> Vec<PathBuf> {
        let entries: Vec<&Node> = match get(data, TS_EXTENDS_KEY) {
            Some(Node::Array(entries)) => entries.iter().collect(),
            Some(entry) => vec![entry],
            None => Vec::new(),
        };
        let Some(folder) = cfg.parent() else {
            return Vec::new();
        };
        entries
            .into_iter()
            .rev()
            .filter_map(text)
            .filter(|entry| !entry.is_empty() && !holds_surrogate(entry) && !entry.contains('\0'))
            .filter_map(|entry| {
                let candidates = if entry.starts_with(CURRENT) {
                    self.written(&folder.join(entry))
                } else {
                    self.package_configs(entry)
                };
                candidates
                    .into_iter()
                    .find(|candidate| self.files.is_file_inside(candidate))
            })
            .collect()
    }

    /// What a relative entry names, as written and with `.json` added
    /// (`_written_extends`); nothing out of the root, or for the root.
    fn written(&self, path: &Path) -> Vec<PathBuf> {
        let root = self.files.root();
        let written = lexical(path);
        if written == root || !written.starts_with(root) {
            return Vec::new();
        }
        let Some(name) = written.file_name() else {
            return Vec::new();
        };
        let mut named = name.to_os_string();
        named.push(TSCONFIG_EXTENSION);
        let extended = written.with_file_name(named);
        vec![written, extended]
    }

    /// `_package_configs`: each entry is looked up once, and only so many.
    fn package_configs(&self, entry: &str) -> Vec<PathBuf> {
        if let Some(known) = self.package_bases.borrow().get(entry) {
            return known.clone();
        }
        let mut bases = self.package_bases.borrow_mut();
        if bases.len() >= TSCONFIG_EXTENDS_VISIT_BUDGET {
            return Vec::new();
        }
        let found = workspace::configs(self.packages, self.files, entry);
        bases.insert(entry.to_owned(), found.clone());
        found
    }

    /// Own `baseUrl` declared directly in `cfg`, if any.
    fn own_base_url(&self, cfg: &Path, data: &Node) -> Option<String> {
        let options = compiler_options(data)?;
        declared_base_url(options)?;
        let directory = directory_prefix(cfg, self.files.root())?;
        Some(format!("{directory}{}", base_prefix(options)))
    }

    /// Own `customConditions` declared directly in `cfg`, if any.
    fn own_custom_conditions(&self, _cfg: &Path, data: &Node) -> Option<BTreeSet<String>> {
        let declared =
            compiler_options(data).and_then(|options| get(options, TS_CUSTOM_CONDITIONS_KEY));
        match declared {
            Some(Node::Array(items)) => {
                Some(items.iter().filter_map(text).map(str::to_owned).collect())
            }
            _ => None,
        }
    }

    /// Own `paths` declared directly in `cfg`, if any, an empty table too.
    fn own_paths(&self, cfg: &Path, data: &Node) -> Option<Rc<DeclaredPaths>> {
        let options = compiler_options(data)?;
        let table = get(options, TS_PATHS_KEY).and_then(members)?;
        let entries = table
            .into_iter()
            .filter_map(|(pattern, targets)| match targets {
                Node::Array(targets) => targets
                    .first()
                    .and_then(text)
                    .map(|target| (pattern.to_owned(), target.to_owned())),
                _ => None,
            })
            .collect();
        Some(Rc::new(DeclaredPaths {
            entries,
            directory: directory_prefix(cfg, self.files.root())?,
            refused_base: declared_base_url(options).is_none()
                && get(options, TS_BASE_URL_KEY).is_some(),
        }))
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

    /// The options `cfg`'s chain gives (`_ConfigReader.resolve`).
    fn rules(&self, cfg: &Path, directory: String, governs: bool) -> Option<Rules> {
        let base_url = self.resolve_option(cfg, Self::own_base_url, &self.base_url_cache);
        let paths = self.resolve_option(cfg, Self::own_paths, &self.paths_cache);
        Some(Rules {
            path: from_root(cfg, self.files.root())?,
            directory,
            aliases: paths.map_or_else(Vec::new, |paths| aliases(&paths, base_url.as_deref())),
            governs,
            base_url,
            custom_conditions: self
                .resolve_option(cfg, Self::own_custom_conditions, &self.conditions_cache)
                .unwrap_or_default(),
        })
    }
}
