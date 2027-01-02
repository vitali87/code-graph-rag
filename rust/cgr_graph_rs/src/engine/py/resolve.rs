//! Which module of the project a Python import names (`_resolve_import_full_name`
//! and `_resolve_relative_import` in
//! `codebase_rag/parsers/import_processor.py`): what the written name alone
//! and the folders of the project say, before any file of it is read.
//!
//! An absolute name is the project's where the root holds its first part, or
//! where a source root answers for it. Python hands over where the source
//! roots are (`PythonLayout` in `codebase_rag/parsers/python_layout.py`); the
//! walk that finds them is not ported yet (docs/reports/PHASE4_PYTHON.md,
//! section 4).

use std::collections::HashMap;
use std::path::{Path, MAIN_SEPARATOR_STR};

use crate::engine::js_ts::resolve::files::Files;

const DOT: char = '.';
/// What a package's folder holds, and a module's file ends in
/// (`cs.PY_PACKAGE_INIT_FILES`, `cs.PY_EXTENSIONS`).
const PACKAGE_FILES: [&str; 2] = ["__init__.py", "__init__.pyi"];
const EXTENSIONS: [&str; 2] = [".py", ".pyi"];
const SOURCE: &str = "py";

/// Where a repository keeps its packages (`PythonLayout`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Layout {
    /// The root is itself a package, whose children import only under its
    /// name.
    pub package: bool,
    /// The root holds a folder of the project's own name.
    pub named: bool,
    /// The source roots by the first part of the names they answer for: each
    /// an import prefix and the dotted folder that answers for it, in the
    /// order they are asked.
    pub roots: HashMap<String, Vec<(String, String)>>,
}

/// The project a run reads, as its imports are resolved.
pub struct Project<'r> {
    pub name: &'r str,
    pub layout: &'r Layout,
    /// What the run has asked of the disk.
    pub files: &'r Files,
}

/// `name` split at its first dot, the dot dropped: itself and "" without one.
pub fn split_first(name: &str) -> (&str, &str) {
    name.split_once(DOT).unwrap_or((name, ""))
}

/// Whether `name` is `prefix` or below it, and what it adds.
fn below<'n>(name: &'n str, prefix: &str) -> Option<&'n str> {
    let rest = name.strip_prefix(prefix)?;
    if rest.is_empty() {
        Some(rest)
    } else {
        rest.strip_prefix(DOT)
    }
}

/// A dotted name as a path.
fn as_path(dotted: &str) -> String {
    dotted.replace(DOT, MAIN_SEPARATOR_STR)
}

impl Project<'_> {
    fn root(&self) -> &Path {
        self.files.root()
    }

    fn inside(&self, name: &str) -> String {
        format!("{}{DOT}{name}", self.name)
    }

    /// `_is_local_module`: whether the root itself holds the folder or the
    /// Python file `name`.
    fn is_local(&self, name: &str) -> bool {
        if self.layout.package {
            return name == self.name;
        }
        self.files.is_dir(&self.root().join(name))
            || EXTENSIONS.iter().any(|extension| {
                let file = self.root().join(format!("{name}{extension}"));
                self.files.is_regular_file(&file)
            })
    }

    /// `_exists_on_disk`: whether the source root `folder` holds `rest` as a
    /// package or module.
    fn holds(&self, folder: &str, rest: &str) -> bool {
        let mut target = self.root().join(as_path(folder));
        if !rest.is_empty() {
            target.push(as_path(rest));
        }
        self.files.is_dir(&target) || self.files.is_regular_file(&target.with_extension(SOURCE))
    }

    /// `resolve_via_source_roots`: the dotted path of `module` under the
    /// source root that answers for it. Of several the one that holds it on
    /// the disk; a sole one is taken at its word.
    fn from_source_root(&self, module: &str) -> Option<String> {
        let candidates = self.layout.roots.get(split_first(module).0)?;
        let mut matches: Vec<(&str, &str)> = candidates
            .iter()
            .filter_map(|(prefix, folder)| Some((below(module, prefix)?, folder.as_str())))
            .collect();
        matches.sort_by_key(|(rest, _)| rest.chars().count());
        let held = matches
            .iter()
            .find(|(rest, folder)| self.holds(folder, rest));
        let sole = matches.first().filter(|_| matches.len() == 1);
        held.or(sole).map(|(rest, folder)| {
            if rest.is_empty() {
                (*folder).to_owned()
            } else {
                format!("{folder}{DOT}{rest}")
            }
        })
    }

    /// `_project_named_source`: the module when a source root holds the
    /// project's own package: `import rtoml` in a clone called `rtoml` means
    /// `python/rtoml`, not the clone's folder. A name only the clone's folder
    /// has keeps that one.
    fn named_source(&self, module: &str) -> Option<String> {
        if self.layout.package {
            return None;
        }
        let mapped = self.from_source_root(module)?;
        let inside = split_first(split_first(module).1).0;
        let named_below = module.contains(DOT);
        if named_below && self.is_local(inside) && !self.is_local(&as_path(&mapped)) {
            return None;
        }
        Some(self.inside(&mapped))
    }

    /// `_resolve_import_full_name`: what the absolute name `module` means.
    pub fn absolute(&self, module: &str) -> String {
        if below(module, self.name).is_some() {
            if self.layout.named {
                return self.inside(module);
            }
            return self
                .named_source(module)
                .unwrap_or_else(|| module.to_owned());
        }
        if self.is_local(split_first(module).0) {
            return self.inside(module);
        }
        self.from_source_root(module)
            .map_or_else(|| module.to_owned(), |mapped| self.inside(&mapped))
    }

    /// `_is_package_qn`: whether the module `module_qn` is a package's own
    /// file, a stub's (`__init__.pyi`) included.
    pub fn is_package(&self, module_qn: &str) -> bool {
        let Some(inner) = below(module_qn, self.name).filter(|_| module_qn != self.name) else {
            return false;
        };
        let folder = self.root().join(inner.replace(DOT, "/"));
        PACKAGE_FILES
            .iter()
            .any(|file| self.files.is_regular_file(&folder.join(file)))
    }

    /// `_resolve_relative_import`: what `dots` and `name` mean in the module
    /// `module_qn`. A climb to the root means the project.
    pub fn relative(&self, module_qn: &str, dots: usize, name: &str) -> String {
        // A package's file already stands for its folder, so the first dot
        // climbs nowhere.
        let climbs = dots.saturating_sub(usize::from(self.is_package(module_qn)));
        let parts: Vec<&str> = module_qn.split(DOT).collect();
        let mut target = parts[..parts.len().saturating_sub(climbs)].to_vec();
        if !name.is_empty() {
            target.extend(name.split(DOT));
        }
        if target.is_empty() {
            return self.name.to_owned();
        }
        target.join(".")
    }
}

#[cfg(test)]
mod tests;
