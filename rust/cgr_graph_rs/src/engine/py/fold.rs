//! The fold's Python sections (docs/reports/PHASE4_PYTHON.md, section 3,
//! "4. Merge"): the definitions of every Python file of a run registered in
//! one registry, in pass 2's walk order, as Python's one registry registers
//! them while pass 2 walks.
//!
//! - **The module names** are the frame's (`merge`), from the claims of every
//!   file of the walk, whatever its language. A Python file that cannot be
//!   read claims none, as pass 2 registers nothing of it.
//! - **Held names.** What another language's file holds under a Python
//!   module's name is held before any registration (`Registry::hold`), so a
//!   definition asking for one takes the `@line` it takes in Python's
//!   registry.
//! - **The names of a file** never depend on another's but by what the
//!   registry hands out: a function's and a class's natural name spells the
//!   names around it as they are written, and a method's its class's as
//!   registered. So a file is read once, on the pool, whatever it clashes
//!   with.
//! - **Where the imports lead.** Once every file is named, each import is
//!   pointed at a module Python can load (`point_imports`), as stage 6 does
//!   first, and a name is followed through the modules that re-export it
//!   (`reexports`).

use std::collections::{HashMap, HashSet};

use super::extract::{Extracted, Registration};
use super::runtime::{RuntimeExports, Value};
use super::{Claim, Interpreter, PythonFile, WalkRules, PYTHON_LANGUAGE};
use crate::engine::go::interfaces::Ordered;
use crate::engine::go::props::{NodeRow, MODULE};
use crate::engine::merge::{FileSummary, Held, NamingInputs, ProjectIndex, Registry};
use crate::engine::own_language::{Family, Names, OwnLanguage};
use crate::engine::py::resolve::Project;
use crate::engine::read::{joined, open_as_file};
use crate::engine::{ignore::PatternError, Engine};

/// Between a qualified name's parts (`cs.SEPARATOR_DOT`).
const DOT: char = '.';
/// What a star import's key starts with, before the module's name.
const STAR: char = '*';
/// The stem of a package's own file (`cs.DIRECTORY_MODULE_STEM_BY_EXT`).
const PACKAGE_STEM: &str = "__init__";

/// A file read under the module name it claims, its definitions not
/// registered yet: `file` holds no rows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Unnamed {
    pub file: PythonFile,
    pub extracted: Extracted,
}

impl Unnamed {
    /// The file with its rows, its Module's first, under the names `registry`
    /// gives its definitions.
    pub fn named(self, registry: &mut Registry) -> PythonFile {
        let Unnamed {
            mut file,
            extracted,
        } = self;
        let module_qn = &file.module_qn;
        let under = |owner: &str, below: &str| format!("{owner}{DOT}{below}");
        let reserved = extracted.reserved.into_iter();
        registry.reserve(
            reserved
                .map(|(below, start)| (under(module_qn, &below), start))
                .collect(),
        );
        let mut rows = vec![NodeRow::new(MODULE, module_qn, extracted.module)];
        for registration in extracted.registrations {
            let Registration {
                label,
                class,
                below,
                name,
                start,
                properties,
            } = registration;
            // The Module's row stands before the first registration's.
            let owner = class.map_or(module_qn, |class| &rows[class + 1].qualified_name);
            let natural = under(owner, &below);
            let qualified_name = registry.register(natural, name, label, start, None);
            rows.push(NodeRow::new(label.name(), &qualified_name, properties));
        }
        registry.reserve(HashMap::new());
        file.rows = rows;
        file
    }
}

/// Python's own files. A notebook is none by its suffix, so its imports stay
/// as they are written, and any import reaches it.
const PYTHON: Family = Family {
    holds: |naming, path| naming.language_of(path) == Some(PYTHON_LANGUAGE),
    entry_stem: |_| Some(PACKAGE_STEM),
};

/// Point what each of `files` imports at a module Python can load
/// (`point_imports_at_own_language_siblings`), in its import map and in what
/// its names hold once it has run.
fn point_imports(files: &mut [PythonFile], index: &ProjectIndex, naming: &NamingInputs<'_>) {
    let own = OwnLanguage::new(&index.modules, naming, PYTHON);
    for file in files {
        let mapping = &mut file.bindings.mapping;
        if mapping.is_empty() || !own.holds(&file.path) {
            continue;
        }
        for (_, target) in mapping {
            if let Some(pointed) = own.target(target, Names::Either) {
                *target = pointed;
            }
        }
        if let Some(runtime) = &mut file.runtime {
            point_runtime(runtime, &own);
        }
    }
}

/// `PythonRuntimeExports.repoint`.
fn point_runtime(runtime: &mut RuntimeExports, own: &OwnLanguage<'_>) {
    let mut known: HashMap<String, String> = HashMap::new();
    let mut point = |key: &mut String, value: &mut Value| {
        let Value::Target(target) = value else {
            return;
        };
        let pointed = known.entry(target.clone()).or_insert_with(|| {
            let pointed = own.target(target, Names::Either);
            pointed.unwrap_or_else(|| target.clone())
        });
        if pointed != target {
            target.clone_from(pointed);
            if key.starts_with(STAR) {
                *key = format!("{STAR}{target}");
            }
        }
    };
    for late in &mut runtime.late {
        for (key, value) in &mut late.among {
            point(key, value);
        }
    }
    for path in &mut runtime.paths {
        // Two star imports may come to one module, whose key is then kept
        // where the first stood.
        let mut pointed: Ordered<String, Value> = Ordered::default();
        for (mut key, mut value) in std::mem::take(path) {
            point(&mut key, &mut value);
            pointed.set(key, value);
        }
        *path = pointed.into_entries();
    }
}

/// What the fold makes of a run's Python files: the project's index, whose
/// modules are those of every claim and whose registry holds Python's
/// definitions; each file it read, in walk order, what it imports pointed at
/// the modules Python loads; and the files it could not read, by their path
/// from the root.
pub struct PythonIndex {
    pub index: ProjectIndex,
    pub files: Vec<PythonFile>,
    pub unreadable: Vec<String>,
}

impl Engine {
    /// The Python files among `claims`, `(place in the walk, path from the
    /// root, language)` of every file of the run that names a module, read on
    /// the pool and folded around the names `held`. A notebook among
    /// them is one the run read as Python. An error where Python raises on a pattern pathspec refuses.
    pub fn python_index(
        &self,
        claims: &[(usize, String, String)],
        naming: &NamingInputs<'_>,
        held: Vec<Held>,
        project: &Project<'_>,
        rules: &WalkRules<'_>,
        interpreter: &dyn Interpreter,
    ) -> Result<PythonIndex, PatternError> {
        let mut family: Vec<(usize, &str)> = claims
            .iter()
            .filter(|(_, _, language)| language == PYTHON_LANGUAGE)
            .map(|(place, path, _)| (*place, path.as_str()))
            .collect();
        family.sort_unstable();
        // A file that cannot be opened claims no module from the first naming
        // on: found out only once named, every other would be named again.
        let opens = self.map_ordered(&family, |(_, path)| {
            open_as_file(&joined(project.files.root(), path)).is_some()
        });
        let mut failed: HashSet<&str> = family
            .iter()
            .zip(opens)
            .filter(|(_, opens)| !opens)
            .map(|((_, path), _)| *path)
            .collect();
        let mut read: HashMap<&str, Unnamed> = HashMap::new();
        let mut index = loop {
            let summaries = claims
                .iter()
                .filter(|(_, path, _)| !failed.contains(path.as_str()))
                .map(|(place, path, language)| {
                    FileSummary::new(*place, path.clone(), language.clone())
                })
                .collect();
            let index = self.merge(summaries, naming)?;
            let module_of: HashMap<&str, &String> = index
                .modules
                .iter()
                .map(|(module_qn, module)| (module.path.as_str(), module_qn))
                .collect();
            let asked: Vec<&str> = family
                .iter()
                .map(|(_, path)| *path)
                .filter(|path| {
                    let held = read.get(path).map(|read| &read.file.module_qn);
                    module_of
                        .get(path)
                        .is_some_and(|module_qn| held != Some(module_qn))
                })
                .collect();
            let named: Vec<Claim> = asked
                .iter()
                .map(|path| Claim {
                    path: (*path).to_owned(),
                    module_qn: module_of[path].clone(),
                    notebook: naming.is_notebook(path),
                })
                .collect();
            let found = self.python_unnamed(project, &named, rules, interpreter);
            let before = failed.len();
            for (path, file) in asked.into_iter().zip(found) {
                match file {
                    Some(file) => {
                        read.insert(path, file);
                    }
                    None => {
                        failed.insert(path);
                    }
                }
            }
            if failed.len() == before {
                read.retain(|path, _| module_of.contains_key(path));
                break index;
            }
        };
        held.into_iter().for_each(|held| index.registry.hold(held));
        let mut files = Vec::with_capacity(read.len());
        let mut unreadable = Vec::new();
        for (_, path) in family {
            if let Some(file) = read.remove(path) {
                files.push(file.named(&mut index.registry));
            } else if failed.contains(path) {
                unreadable.push(path.to_owned());
            }
        }
        point_imports(&mut files, &index, naming);
        Ok(PythonIndex {
            index,
            files,
            unreadable,
        })
    }
}

#[cfg(test)]
pub(super) mod tests;
