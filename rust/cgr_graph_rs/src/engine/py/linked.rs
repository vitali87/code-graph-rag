//! What the fold of a run's Python files leaves for the passes after it: what
//! is defined where, what each module binds and each class extends, and the
//! files themselves, to be read again.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;

use super::fold::{Base, PythonIndex};
use super::props::NON_METHOD_MEMBERS;
use super::reexports::Tables;
use super::resolve::Layout;
use super::{Claim, PythonFile};
use crate::engine::base_search::Others;
use crate::engine::go::props::Value;
use crate::engine::merge::ProjectIndex;
use crate::engine::read::Sources;

/// What the run that made the fold knows besides it.
pub struct Run {
    pub root: PathBuf,
    pub project_name: String,
    /// Where the project keeps its packages.
    pub layout: Layout,
    /// The bytes the run read itself, by their path from the root.
    pub sources: Arc<Sources>,
    /// The text of the standard library's table.
    pub library: String,
}

pub struct Linked {
    pub root: PathBuf,
    pub project_name: String,
    pub layout: Layout,
    pub sources: Arc<Sources>,
    pub library: String,
    /// The modules of every claim, and the definitions of Python's.
    pub index: ProjectIndex,
    /// The label of each name another language's definition holds, and the
    /// names a class can extend.
    pub foreign: HashMap<String, String>,
    pub foreign_types: HashSet<String>,
    /// The fold registers every language's names in one registry, so there is
    /// no class to look for besides them.
    pub others: Others,
    pub tables: Tables,
    pub bases: Vec<Base>,
    /// The Python files that were read, in the walk's order.
    pub claims: Vec<Claim>,
    /// The names a class's body binds to something else than a method, by the
    /// class (`set_non_method_members`).
    pub non_methods: HashMap<String, HashSet<String>>,
}

impl Linked {
    /// What `fold` leaves, and its files for the run to write; `is_notebook`
    /// says so of a file by its path.
    pub fn new(
        run: Run,
        fold: PythonIndex,
        is_notebook: impl Fn(&str) -> bool,
    ) -> (Linked, Vec<PythonFile>) {
        let claim = |file: &PythonFile| Claim {
            path: file.path.clone(),
            module_qn: file.module_qn.clone(),
            notebook: is_notebook(&file.path),
        };
        let mut non_methods = HashMap::new();
        for row in fold.files.iter().flat_map(|file| &file.rows) {
            let mut properties = row.properties.iter();
            if let Some((_, Value::List(members))) =
                properties.find(|(key, _)| *key == NON_METHOD_MEMBERS)
            {
                non_methods.insert(
                    row.qualified_name.clone(),
                    members.iter().cloned().collect(),
                );
            }
        }
        let linked = Linked {
            root: run.root,
            project_name: run.project_name,
            layout: run.layout,
            sources: run.sources,
            library: run.library,
            index: fold.index,
            foreign: fold.foreign,
            foreign_types: fold.foreign_types,
            others: Others::default(),
            tables: fold.tables,
            bases: fold.bases,
            claims: fold.files.iter().map(claim).collect(),
            non_methods,
        };
        (linked, fold.files)
    }
}
