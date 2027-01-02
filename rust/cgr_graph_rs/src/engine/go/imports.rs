//! Where a Go import binds: a port of `resolve_go_import_path` and the
//! mapping `_parse_go_import_spec` makes with it
//! (`codebase_rag/parsers/go/module_paths.py`, `import_processor.py`).
//!
//! A Go import path starts with a module path (`github.com/acme/tool/pkg`),
//! never a path from the repository's root, so each `go.mod` the module
//! discovery found maps its module path to its folder. The longest module
//! path that prefixes an import wins, and its remainder names the
//! package's folder under it; among several of that length, one whose
//! folder holds the package on disk is preferred (#941), and for an import
//! of a module's root, one whose root folder holds a package other than
//! `main`. A first-party import binds `project.dotted.folder`; any other
//! keeps its path as written. The discovery (an `rglob` of its own) stays
//! Python's until the type checker's driver, which walks the same anchors,
//! moves (step 5): its answer is an input here, as the naming rules are.

use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::path::{Path, PathBuf};

use crate::engine::checkout_read::read_checkout_bytes;

use super::extract::WrittenImport;
use super::package::root_package_clause;

const SLASH: char = '/';
const DOT: char = '.';
const DOT_TEXT: &str = ".";
/// The extension of a Go file a root folder may hold, and the clause that
/// makes a package no import can name (`cs.GO_PACKAGE_MAIN`).
const GO_SUFFIX: &str = ".go";
const MAIN_PACKAGE: &str = "main";
/// What a test file's name ends with.
const TEST_SUFFIX: &str = "_test.go";

/// A module the discovery found: its module path, its folder from the root
/// dotted (empty for the root), and its folder on disk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModulePath {
    pub module_path: String,
    pub dotted: String,
    pub anchor: PathBuf,
}

/// What each distinct import path of `paths` binds, in order: `project`
/// and the folder under it for a first-party package, else the path as
/// written.
pub fn import_targets(
    module_paths: &[ModulePath],
    project_name: &str,
    paths: &BTreeSet<String>,
) -> Vec<(String, String)> {
    paths
        .iter()
        .map(|path| {
            let target = match resolve(module_paths, path) {
                Some(dotted) if dotted.is_empty() => project_name.to_owned(),
                Some(dotted) => format!("{project_name}{DOT}{dotted}"),
                None => path.clone(),
            };
            (path.clone(), target)
        })
        .collect()
}

/// The name each package folder's files declare, by the target an import of
/// it binds: what an import without an alias is called in code, whatever its
/// folder is named. `clauses` holds each Go file's path and package clause. A
/// folder's tests and its `main` files name nothing an import reaches, and a
/// folder whose other files disagree has no name.
pub fn package_names<'a>(
    project_name: &str,
    clauses: impl Iterator<Item = (&'a str, &'a str)>,
) -> HashMap<String, String> {
    let mut names: HashMap<&str, Option<&str>> = HashMap::new();
    for (path, clause) in clauses {
        if clause == MAIN_PACKAGE || path.ends_with(TEST_SUFFIX) {
            continue;
        }
        let folder = path.rsplit_once(SLASH).map_or("", |(folder, _)| folder);
        names
            .entry(folder)
            .and_modify(|name| *name = name.filter(|name| *name == clause))
            .or_insert(Some(clause));
    }
    names
        .into_iter()
        .filter_map(|(folder, name)| {
            let target = if folder.is_empty() {
                project_name.to_owned()
            } else {
                format!("{project_name}{DOT}{}", folder.replace(SLASH, DOT_TEXT))
            };
            Some((target, name?.to_owned()))
        })
        .collect()
}

/// Gives each import of a file written without an alias its package's name
/// (`package_names`), by the target its path binds (`targets`). A name two of
/// the file's imports would share is given to neither: Go compiles no such
/// file, so which of them a call means is not known.
pub fn name_by_package(
    imports: &mut [WrittenImport],
    targets: &HashMap<String, String>,
    names: &HashMap<String, String>,
) {
    let named: Vec<String> = imports
        .iter()
        .map(|import| {
            let name = names.get(&targets[&import.path]);
            name.filter(|_| import.assumed)
                .unwrap_or(&import.local)
                .clone()
        })
        .collect();
    let mut users: HashMap<&str, BTreeSet<&str>> = HashMap::new();
    for (name, import) in named.iter().zip(imports.iter()) {
        users.entry(name).or_default().insert(&import.path);
    }
    let alone: Vec<bool> = named
        .iter()
        .map(|name| users[name.as_str()].len() == 1)
        .collect();
    for ((import, name), alone) in imports.iter_mut().zip(named).zip(alone) {
        if alone {
            import.local = name;
        }
    }
}

/// `resolve_go_import_path`: the import's package folder from the root,
/// dotted (`""` for a module's root), or None for a package of no module
/// the repository holds.
pub fn resolve(module_paths: &[ModulePath], import_path: &str) -> Option<String> {
    let mut matches: Vec<(&str, String, bool)> = Vec::new();
    for module in module_paths {
        if import_path == module.module_path {
            matches.push((
                &module.module_path,
                module.dotted.clone(),
                has_importable_root_package(&module.anchor),
            ));
        } else if let Some(rel) = import_path
            .strip_prefix(module.module_path.as_str())
            .and_then(|rest| rest.strip_prefix(SLASH))
        {
            let dotted_rel = rel.replace(SLASH, DOT_TEXT);
            let candidate = if module.dotted.is_empty() {
                dotted_rel
            } else {
                format!("{}{DOT}{dotted_rel}", module.dotted)
            };
            let exists = fs::metadata(module.anchor.join(rel)).is_ok_and(|meta| meta.is_dir());
            matches.push((&module.module_path, candidate, exists));
        }
    }
    let longest = matches.iter().map(|(module, _, _)| module.len()).max()?;
    let top: Vec<&(&str, String, bool)> = matches
        .iter()
        .filter(|(module, _, _)| module.len() == longest)
        .collect();
    top.iter()
        .find(|(_, _, exists)| *exists)
        .or(top.first())
        .map(|(_, candidate, _)| candidate.clone())
}

/// `_has_importable_root_package`: whether a Go file directly in `anchor`,
/// a regular file read as UTF-8, declares a package other than `main`.
fn has_importable_root_package(anchor: &Path) -> bool {
    let Ok(entries) = fs::read_dir(anchor) else {
        return false;
    };
    entries.flatten().any(|entry| {
        let path = entry.path();
        let name = entry.file_name();
        // A name that is not UTF-8 still has its suffix, as pathlib reads it.
        let name = name.to_string_lossy();
        let suffix_at = name.rfind(DOT).filter(|&at| at > 0 && at < name.len() - 1);
        if suffix_at.map(|at| &name[at..]) != Some(GO_SUFFIX) {
            return false;
        }
        let Ok(bytes) = read_checkout_bytes(anchor, &path, true, usize::MAX) else {
            return false;
        };
        let Ok(text) = String::from_utf8(bytes) else {
            return false;
        };
        root_package_clause(&text).is_some_and(|clause| clause != MAIN_PACKAGE)
    })
}
