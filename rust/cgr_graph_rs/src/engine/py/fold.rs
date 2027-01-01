//! The fold's Python sections (docs/reports/PHASE4_PYTHON.md, section 3,
//! "4. Merge"): the definitions of every Python file of a run registered in
//! one registry, in pass 2's walk order, as Python's one registry registers
//! them while pass 2 walks.
//!
//! - **The module names** are the frame's (`merge`), from the claims of every
//!   file of the walk, whatever its language. A Python file that cannot be
//!   read claims none, as pass 2 registers nothing of it.
//! - **Held names.** What another language's file holds under a Python
//!   module's name, and what a notebook does, is held before any registration
//!   (`Registry::hold`), so a definition asking for one takes the `@line` it
//!   takes in Python's registry.
//! - **The names of a file** never depend on another's but by what the
//!   registry hands out: a function's and a class's natural name spells the
//!   names around it as they are written, and a method's its class's as
//!   registered. So a file is read once, on the pool, whatever it clashes
//!   with.

use std::collections::{HashMap, HashSet};

use super::extract::{Extracted, Registration};
use super::{Claim, Interpreter, PythonFile, WalkRules, PYTHON_LANGUAGE};
use crate::engine::go::props::{NodeRow, MODULE};
use crate::engine::merge::{FileSummary, Held, NamingInputs, ProjectIndex, Registry};
use crate::engine::py::resolve::Project;
use crate::engine::read::{joined, open_as_file};
use crate::engine::{ignore::PatternError, Engine};

/// Between a qualified name's parts (`cs.SEPARATOR_DOT`).
const DOT: char = '.';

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

/// What the fold makes of a run's Python files: the project's index, whose
/// modules are those of every claim and whose registry holds Python's
/// definitions; each file it read, in walk order; and the files it could not
/// read, by their path from the root.
pub struct PythonIndex {
    pub index: ProjectIndex,
    pub files: Vec<PythonFile>,
    pub unreadable: Vec<String>,
}

impl Engine {
    /// The Python files among `claims`, `(place in the walk, path from the
    /// root, language)` of every file of the run that names a module, read on
    /// the pool and folded around the names `held`. A notebook is not read
    /// yet. An error where Python raises on a pattern pathspec refuses.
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
            .filter(|(_, path, language)| language == PYTHON_LANGUAGE && !naming.is_notebook(path))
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
        Ok(PythonIndex {
            index,
            files,
            unreadable,
        })
    }
}

#[cfg(test)]
mod tests;
