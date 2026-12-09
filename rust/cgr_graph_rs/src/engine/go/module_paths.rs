//! The repository's Go modules and the package an import path names: a port
//! of `discover_go_module_paths` and `resolve_go_import_path` in
//! `codebase_rag/parsers/go/module_paths.py`.
//!
//! A Go import path starts with its module's path (`example.com/tool/pkg`),
//! so no local import names a module of the index directly. Each `go.mod`
//! file's `module` directive is mapped to the folder holding it, and an
//! import path under one names the package folder below that module, as a
//! dotted path from the root. The `go.mod` files are found as Python's
//! `rglob_files` finds them: every folder `os.walk` enters, top-down, in the
//! order the system lists them, links to folders not followed and a Windows
//! junction left out where the repository walk leaves it out; a file whose
//! folder, or any folder above it, the walk ignores by name is left out.

use std::collections::HashSet;
use std::ffi::{OsStr, OsString};
use std::fs;
use std::path::{Path, PathBuf};

use super::package::root_package_clause;
use super::read_head;
use crate::engine::discover::list;
use crate::engine::ignore::python_str::{split, splitlines};
use crate::engine::lstat::WalkRoot;

#[cfg(test)]
mod tests;

/// The file a Go module is declared in (`cs.DEP_FILE_GOMOD`).
const GO_MOD: &str = "go.mod";
/// The directive naming the module (`cs.GO_KEYWORD_MODULE`).
const MODULE_KEYWORD: &str = "module";
/// What starts a comment in `go.mod` (`cs.GO_MOD_COMMENT_PREFIX`).
const COMMENT: &str = "//";
/// A Go source file's suffix (`cs.EXT_GO`).
const GO_SUFFIX: &str = ".go";
/// The one package no other package can import (`cs.GO_PACKAGE_MAIN`).
const PACKAGE_MAIN: &str = "main";
/// Between an import path's parts.
const SLASH: char = '/';
/// Between a dotted path's parts.
const DOT: char = '.';

/// A `go.mod` file's module: its path, the folder holding the file as a
/// dotted path from the root (empty for the root itself), and that folder.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModulePath {
    pub module: String,
    pub dotted: String,
    pub anchor: PathBuf,
}

/// Whether a listed file's name is `go.mod` as `fnmatch.filter` matches it:
/// exactly off Windows, ignoring case on Windows, where `os.path.normcase`
/// lowers both sides.
fn is_go_mod(name: &OsStr) -> bool {
    if cfg!(windows) {
        name.to_str()
            .is_some_and(|name| name.to_lowercase() == GO_MOD)
    } else {
        name == GO_MOD
    }
}

/// The `module` directive of the `go.mod` file at `path`, `_module_directive`:
/// None where the file is no regular file once links are followed, cannot be
/// read or is not UTF-8, or declares no module.
fn module_directive(path: &Path) -> Option<String> {
    let text = String::from_utf8(read_head(path, usize::MAX)?).ok()?;
    let module = splitlines(&text).find_map(|line| {
        let code = line.split(COMMENT).next().unwrap_or_default();
        let mut parts = split(code);
        match (parts.next(), parts.next()) {
            (Some(MODULE_KEYWORD), Some(module)) => Some(module.to_owned()),
            _ => None,
        }
    });
    module
}

/// A folder name the walk may store: no name it leaves out by itself
/// (`cs.IGNORE_PATTERNS`), and valid UTF-8 (`is_utf8_name`).
fn kept_folder(name: &OsStr, ignored: &HashSet<String>) -> bool {
    name.to_str().is_some_and(|name| !ignored.contains(name))
}

/// Every `go.mod` file under `root`, in the order `rglob_files` yields them,
/// each with the folders from the root to its own.
fn go_mod_files(root: &Path) -> Vec<(PathBuf, Vec<OsString>)> {
    let walk_root = WalkRoot::new(root);
    let mut found = Vec::new();
    // `os.walk`'s own stack: a folder is listed, its files yielded, then its
    // folders entered in the order listed.
    let mut stack: Vec<(PathBuf, Vec<OsString>)> = vec![(root.to_path_buf(), Vec::new())];
    while let Some((dirpath, parts)) = stack.pop() {
        let Some(entries) = list(dirpath.as_os_str(), &walk_root) else {
            continue;
        };
        let mut folders = Vec::new();
        for entry in &entries {
            if entry.is_dir {
                // A link to a folder is listed as one but never entered.
                if !entry.is_link() {
                    folders.push(entry.name.clone());
                }
            } else if is_go_mod(&entry.name) {
                found.push((dirpath.join(&entry.name), parts.clone()));
            }
        }
        for name in folders.into_iter().rev() {
            let mut below = parts.clone();
            below.push(name.clone());
            stack.push((dirpath.join(name), below));
        }
    }
    found
}

/// The modules the `go.mod` files under `root` declare, longest module path
/// first, then by path and folder, as `discover_go_module_paths` orders
/// them: a nested module then shadows an enclosing one on a shared prefix,
/// and two files declaring one module resolve alike on every run.
pub fn discover(root: &Path, ignored: &HashSet<String>) -> Vec<ModulePath> {
    let mut modules: Vec<ModulePath> = go_mod_files(root)
        .into_iter()
        .filter(|(_, parts)| parts.iter().all(|part| kept_folder(part, ignored)))
        .filter_map(|(path, parts)| {
            let module = module_directive(&path)?;
            let dotted = parts
                .iter()
                .map(|part| part.to_string_lossy())
                .collect::<Vec<_>>()
                .join(&DOT.to_string());
            let anchor = path.parent().map(Path::to_path_buf).unwrap_or_default();
            Some(ModulePath {
                module,
                dotted,
                anchor,
            })
        })
        .collect();
    // Stable, as Python's sort is, so two files of one module and folder
    // keep the walk's order.
    modules.sort_by(|a, b| {
        b.module
            .chars()
            .count()
            .cmp(&a.module.chars().count())
            .then_with(|| a.module.cmp(&b.module))
            .then_with(|| a.dotted.cmp(&b.dotted))
    });
    modules
}

/// pathlib's `Path.suffix` is `.go`: the name ends in it after at least one
/// other character.
fn has_go_suffix(name: &OsStr) -> bool {
    let bytes = name.as_encoded_bytes();
    bytes.len() > GO_SUFFIX.len() && bytes.ends_with(GO_SUFFIX.as_bytes())
}

/// Whether a Go file directly in `anchor` declares a package other than
/// `main`, `_has_importable_root_package`: a module root whose files are all
/// `package main` (a dependency-pinning stub) holds nothing to import. Each
/// file is read whole as UTF-8; one that cannot be is passed over.
fn has_importable_root_package(anchor: &Path) -> bool {
    let Ok(entries) = fs::read_dir(anchor) else {
        return false;
    };
    let mut files = Vec::new();
    for entry in entries {
        let Ok(entry) = entry else {
            // `Path.iterdir` raises, and the answer is False.
            return false;
        };
        let name = entry.file_name();
        if has_go_suffix(&name) {
            files.push(anchor.join(name));
        }
    }
    files.iter().any(|path| {
        read_head(path, usize::MAX)
            .and_then(|bytes| String::from_utf8(bytes).ok())
            .and_then(|text| root_package_clause(&text))
            .is_some_and(|clause| clause != PACKAGE_MAIN)
    })
}

/// The package folder `import_path` names among `modules`, as a dotted path
/// from the root (empty when it names a module's root), or None for a path
/// outside every module: `resolve_go_import_path`. The longest module path
/// that is a prefix decides; among the modules declaring that same path,
/// the first whose folder holds the package on disk wins, else the first
/// (#941).
pub fn resolve(modules: &[ModulePath], import_path: &str) -> Option<String> {
    let mut matches: Vec<(usize, String, bool)> = Vec::new();
    for module in modules {
        if import_path == module.module {
            matches.push((
                module.module.chars().count(),
                module.dotted.clone(),
                has_importable_root_package(&module.anchor),
            ));
        } else if let Some(rel) = import_path
            .strip_prefix(module.module.as_str())
            .and_then(|rest| rest.strip_prefix(SLASH))
        {
            let dotted_rel = rel.replace(SLASH, &DOT.to_string());
            let candidate = if module.dotted.is_empty() {
                dotted_rel
            } else {
                format!("{}{DOT}{dotted_rel}", module.dotted)
            };
            matches.push((
                module.module.chars().count(),
                candidate,
                module.anchor.join(rel).is_dir(),
            ));
        }
    }
    let longest = matches.iter().map(|(length, _, _)| *length).max()?;
    let mut top = matches
        .into_iter()
        .filter(|(length, _, _)| *length == longest);
    let first = top.next()?;
    if first.2 {
        return Some(first.1);
    }
    Some(
        top.find(|(_, _, exists)| *exists)
            .map_or(first.1, |(_, candidate, _)| candidate),
    )
}
