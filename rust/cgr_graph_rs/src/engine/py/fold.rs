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
//! - **The classes' bases** are named as the files register, and again, as
//!   stage 6 does, once every definition is there (`bases`). Then the methods
//!   that override the standard library's, and those read as attributes, are
//!   known (`methods`).

use std::collections::{HashMap, HashSet};

use super::bases::{Deferred, InFile, Parent, Stage};
use super::extract::{Containment, Extracted, Registration};
use super::facts::is_enum;
use super::methods::{self, library_names, Descriptors};
use super::props::OVERRIDES_EXTERNAL;
use super::reexports::Tables;
use super::rows::{located, Parent as Container};
use super::runtime::{RuntimeExports, Value};
use super::stdlib::Library;
use super::{Claim, Interpreter, PythonFile, WalkRules, PYTHON_LANGUAGE};
use crate::engine::base_search::Others;
use crate::engine::go::interfaces::Ordered;
use crate::engine::go::props::{NodeRow, Value as Property, MODULE};
use crate::engine::js_ts::facts::{constant_members, Owner};
use crate::engine::merge::{FileSummary, Held, Label, NamingInputs, ProjectIndex, Registry};
use crate::engine::own_language::{Family, Names, OwnLanguage};
use crate::engine::py::resolve::Project;
use crate::engine::read::{joined, open_as_file, Sources};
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
    /// gives its definitions, and its classes' bases by what is registered so
    /// far, a method that overrides one of `library`'s classes marked;
    /// `is_module` as `InFile::new` takes it.
    pub fn named(
        self,
        registry: &mut Registry,
        library: &Library<'_>,
        is_module: bool,
    ) -> (PythonFile, Vec<Deferred>) {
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
        let mut parents = Vec::with_capacity(extracted.registrations.len());
        // Where each function and method starts (`function_locations`).
        let mut places = HashMap::new();
        let in_file = InFile::new(module_qn, &file.bindings.mapping, is_module);
        let mut bases = Vec::new();
        file.members = constant_members(module_qn, extracted.constants);
        file.folded = extracted.folded;
        // The names the library's classes that a class extends have, by the
        // class's place among the registrations.
        let mut overridden: HashMap<usize, HashSet<&str>> = HashMap::new();
        for (place, registration) in extracted.registrations.into_iter().enumerate() {
            let Registration {
                label,
                containment,
                below,
                name,
                start,
                mut properties,
                bases: written,
                mut members,
                invoked,
            } = registration;
            if !invoked.is_empty() {
                file.invoked.push((place, invoked));
            }
            let parent = match containment {
                Containment::Module => Container::Module,
                Containment::Within(outer) => Container::Function(under(module_qn, &outer)),
                // The Module's row stands before the first registration's.
                Containment::Member(class) => {
                    let names = overridden.get(&class);
                    if names.is_some_and(|names| names.contains(name.as_str())) {
                        properties.push((OVERRIDES_EXTERNAL, Property::Bool(true)));
                    }
                    Container::Class(rows[class + 1].qualified_name.clone())
                }
            };
            let owner = match &parent {
                Container::Class(class) => class,
                _ => module_qn,
            };
            let qualified_name = registry.register(under(owner, &below), name, label, start, None);
            rows.push(NodeRow::new(label.name(), &qualified_name, properties));
            parents.push(parent);
            if label != Label::Class {
                places.insert(start, rows.len() - 1);
            }
            if !written.is_empty() {
                let named = in_file.named(registry, &qualified_name, written);
                let names = library_names(library, registry, &named);
                if !names.is_empty() {
                    overridden.insert(place, names);
                }
                if !is_enum(&named) {
                    members.variants.clear();
                }
                bases.extend(named);
            }
            let owner = Owner {
                label: label.name(),
                registered: label,
                qualified_name: &qualified_name,
                module_qn,
                path: &file.path,
            };
            owner.add(members, &mut file.members, &mut file.pending);
        }
        registry.reserve(HashMap::new());
        for (parent, row) in parents.iter_mut().zip(&rows[1..]) {
            located(parent, row, &rows, &places);
        }
        file.parents = parents;
        file.rows = rows;
        (file, bases)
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

/// A class's base: as pass 2 names it, and what stage 6 names it, None where
/// it writes no edge and the first name stays.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Base {
    pub deferred: Deferred,
    pub parent: Option<Parent>,
}

/// What the fold makes of a run's Python files: the project's index, whose
/// modules are those of every claim and whose registry holds Python's
/// definitions; the label of each name another language holds among them, and
/// which of these a class can extend; each file it read, in walk order, what it imports pointed at the modules Python
/// loads; what their names are followed by; the bases of their classes, in the
/// order the classes register; and the files it could not read, by their path
/// from the root.
pub struct PythonIndex {
    pub index: ProjectIndex,
    pub foreign: HashMap<String, String>,
    pub foreign_types: HashSet<String>,
    pub files: Vec<PythonFile>,
    pub tables: Tables,
    pub bases: Vec<Base>,
    pub unreadable: Vec<String>,
}

/// A name another language's definition holds, the label the run's registry
/// has it with, and whether a class can extend it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Foreign {
    pub held: Held,
    pub label: String,
    pub is_type: bool,
}

/// A run's Python files read for the fold: the modules every claim names, each
/// Python file read and extracted under its module's name, in walk order, and
/// the Python files that could not be read.
#[derive(Default)]
pub struct Prepared {
    pub index: ProjectIndex,
    pub files: Vec<Unnamed>,
    pub unreadable: Vec<String>,
}

/// Where a run's Python files are read from and how: the project, but for the
/// bytes the run read itself (`sources`), the rules of the walk and the
/// interpreter.
#[derive(Clone, Copy)]
pub struct Reads<'r> {
    pub project: &'r Project<'r>,
    pub sources: &'r Sources,
    pub rules: &'r WalkRules<'r>,
    pub interpreter: &'r dyn Interpreter,
}

impl Engine {
    /// The Python files among `claims`, `(place in the walk, path from the
    /// root, language)` of every file of the run that names a module, read on
    /// the pool and folded around the names `held`. An error where Python
    /// raises on a pattern pathspec refuses.
    pub fn python_index(
        &self,
        claims: &[(usize, String, String)],
        naming: &NamingInputs<'_>,
        held: Vec<Foreign>,
        project: &Project<'_>,
        rules: &WalkRules<'_>,
        interpreter: &dyn Interpreter,
    ) -> Result<PythonIndex, PatternError> {
        let reads = Reads {
            project,
            sources: &Sources::new(),
            rules,
            interpreter,
        };
        let prepared = self.python_prepare(claims, naming, &reads, None)?;
        Ok(self.python_fold(prepared, naming, held, &rules.library))
    }

    /// The Python files among `claims`, as `python_index` takes them, read on
    /// the pool, each under the name the claims give its module. A file that
    /// cannot be read claims none, as pass 2 registers nothing of it.
    ///
    /// With `ahead`, what the same files read before pass 2, a file is read
    /// again only where the claims now name its module otherwise, and one that
    /// could not be read then is not read now, as pass 2 met nothing of it.
    pub fn python_prepare(
        &self,
        claims: &[(usize, String, String)],
        naming: &NamingInputs<'_>,
        reads: &Reads<'_>,
        ahead: Option<Prepared>,
    ) -> Result<Prepared, PatternError> {
        let root = reads.project.files.root();
        let mut family: Vec<(usize, &str)> = claims
            .iter()
            .filter(|(_, _, language)| language == PYTHON_LANGUAGE)
            .map(|(place, path, _)| (*place, path.as_str()))
            .collect();
        family.sort_unstable();
        let ahead = ahead.unwrap_or_default();
        let unread: HashSet<String> = ahead.unreadable.into_iter().collect();
        let mut read: HashMap<String, Unnamed> = ahead
            .files
            .into_iter()
            .map(|read| (read.file.path.clone(), read))
            .collect();
        // A file that cannot be opened claims no module from the first naming
        // on: found out only once named, every other would be named again.
        let opens = self.map_ordered(&family, |(_, path)| {
            read.contains_key(*path)
                || !unread.contains(*path)
                    && (reads.sources.contains_key(*path)
                        || open_as_file(&joined(root, path)).is_some())
        });
        let mut failed: HashSet<&str> = family
            .iter()
            .zip(opens)
            .filter(|(_, opens)| !opens)
            .map(|((_, path), _)| *path)
            .collect();
        loop {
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
                    let held = read.get(*path).map(|read| &read.file.module_qn);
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
            let found = self.python_unnamed(&named, reads);
            let before = failed.len();
            for (path, file) in asked.into_iter().zip(found) {
                match file {
                    Some(file) => {
                        read.insert(path.to_owned(), file);
                    }
                    None => {
                        failed.insert(path);
                    }
                }
            }
            if failed.len() > before {
                continue;
            }
            let files = family
                .iter()
                .filter(|(_, path)| module_of.contains_key(path))
                .filter_map(|(_, path)| read.remove(*path))
                .collect();
            let unreadable = family
                .iter()
                .filter(|(_, path)| failed.contains(path))
                .map(|(_, path)| (*path).to_owned())
                .collect();
            return Ok(Prepared {
                index,
                files,
                unreadable,
            });
        }
    }

    /// The files of `prepared`, as the claims name them now, folded around
    /// the names `held`, by the standard library's classes `library`.
    pub fn python_fold(
        &self,
        prepared: Prepared,
        naming: &NamingInputs<'_>,
        held: Vec<Foreign>,
        library: &Library<'_>,
    ) -> PythonIndex {
        let Prepared {
            mut index,
            files: read,
            unreadable,
        } = prepared;
        let mut foreign = HashMap::new();
        let mut foreign_types = HashSet::new();
        for Foreign {
            held,
            label,
            is_type,
        } in held
        {
            if is_type {
                foreign_types.insert(held.qualified_name.clone());
            }
            foreign.insert(held.qualified_name.clone(), label);
            index.registry.hold(held);
        }
        let is_module = |path: &str| naming.language_of(path) == Some(PYTHON_LANGUAGE);
        let mut files = Vec::with_capacity(read.len());
        // Each base and its class's file, by its place among `files`.
        let mut deferred: Vec<(usize, Deferred)> = Vec::new();
        for file in read {
            let is_module = is_module(&file.file.path);
            let (file, bases) = file.named(&mut index.registry, library, is_module);
            deferred.extend(bases.into_iter().map(|base| (files.len(), base)));
            files.push(file);
        }
        point_imports(&mut files, &index, naming);
        let tables = Tables::new(&files, is_module);
        let others = Others::default();
        let stage = Stage::new(
            &index.registry,
            &others,
            &tables,
            &foreign_types,
            naming.project_name,
        );
        let parents = self.map_ordered(&deferred, |(file, base)| {
            stage.resolve(&files[*file].module_qn, base)
        });
        let bases: Vec<Base> = deferred
            .into_iter()
            .zip(parents)
            .map(|((_, deferred), parent)| Base { deferred, parent })
            .collect();
        let descriptors = Descriptors::new(&index.registry, &tables, &bases);
        let properties = self.map_ordered(&files, |file| descriptors.of(file));
        methods::mark(&mut files, properties);
        PythonIndex {
            index,
            foreign,
            foreign_types,
            files,
            tables,
            bases,
            unreadable,
        }
    }
}

#[cfg(test)]
pub(super) mod tests;
