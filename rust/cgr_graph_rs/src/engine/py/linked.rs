//! What the fold of a run's Python files leaves for the passes after it: what
//! is defined where, what each module binds and each class extends, and the
//! files themselves, to be read again.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;

use super::calls::properties::Properties;
use super::constructors::Constructor;
use super::fold::{Base, PythonIndex};
use super::props::{MEMBER_ALIASES, NON_METHOD_MEMBERS};
use super::reexports::Tables;
use super::resolve::Layout;
use super::rows::Parent;
use super::{Claim, PythonFile};
use crate::engine::base_search::Others;
use crate::engine::go::props::{NodeRow, Value, DECORATORS, START_COL, START_LINE};
use crate::engine::js_ts::props::IS_PROPERTY;
use crate::engine::merge::registry::container_of;
use crate::engine::merge::{Label, ProjectIndex};
use crate::engine::read::Sources;
use crate::trees::interface::Invoked;

/// What a method that never runs itself is decorated with
/// (`cs.ABSTRACT_DECORATORS`).
const ABSTRACT_DECORATORS: [&str; 2] = ["abstractmethod", "abstractproperty"];

/// The strings of a row's list `key`.
fn strings<'r>(row: &'r NodeRow, key: &str) -> &'r [String] {
    let found = row.properties.iter().find(|(held, _)| *held == key);
    match found {
        Some((_, Value::List(strings))) => strings,
        _ => &[],
    }
}

/// `_is_abstract_decorator`, of one decorator as it is written.
fn is_abstract(decorator: &str) -> bool {
    let called = decorator.trim_start_matches(|character| "@#[]() ".contains(character));
    let name = called.split('(').next().unwrap_or_default();
    let name = name.rsplit('.').next().unwrap_or_default();
    let name = name.trim_end_matches(|character| ")] ".contains(character));
    ABSTRACT_DECORATORS.contains(&name)
}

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
    /// The md5 of what was read of each, by its path: a file that holds other
    /// bytes by the time its calls are read has its definitions elsewhere.
    pub digests: HashMap<String, String>,
    /// The names a class's body binds to something else than a method, by the
    /// class (`set_non_method_members`).
    pub non_methods: HashMap<String, HashSet<String>>,
    /// The methods each other name in a class's body stands for, by that
    /// name's own qualified name (`add_member_alias`).
    pub member_aliases: HashMap<String, Vec<String>>,
    /// The methods that only say what a class below has (`mark_abstract`).
    pub abstract_methods: HashSet<String>,
    pub properties: Properties,
    /// The functions and methods of each module by the row and the column
    /// they start at (`function_locations`).
    pub places: HashMap<String, HashMap<(usize, usize), Placed>>,
    /// The parameters that each function calls, with their places
    /// (`callable_params`).
    pub callable_params: HashMap<String, Vec<(String, usize)>>,
    /// What the constructor of each class keeps, and the attributes that some
    /// class keeps something in (`constructor_field_names`).
    pub constructors: HashMap<String, Constructor>,
    pub kept_attributes: HashSet<String>,
}

/// A function as it was registered (`FunctionLocation`).
pub struct Placed {
    pub label: &'static str,
    pub qualified_name: String,
    /// The class whose method it is.
    pub class: Option<String>,
    /// The parameters it calls, and where.
    pub invoked: Vec<Invoked>,
}

/// The functions of `file` by where they start.
fn places(file: &PythonFile) -> HashMap<(usize, usize), Placed> {
    let invoked = file.invoked.iter().map(|(place, found)| (*place, found));
    let invoked: HashMap<usize, &Vec<Invoked>> = invoked.collect();
    let defined = file.rows.iter().skip(1).zip(&file.parents).enumerate();
    let placed = defined.filter_map(|(at, (row, parent))| {
        let class = match parent {
            Parent::Class(class) if row.label == Label::Method.name() => Some(class.clone()),
            _ if row.label == Label::Function.name() => None,
            _ => return None,
        };
        let number = |key| {
            let mut properties = row.properties.iter();
            match properties.find(|(held, _)| *held == key) {
                Some((_, Value::Number(number))) => Some(*number),
                _ => None,
            }
        };
        let place = (number(START_LINE)?.checked_sub(1)?, number(START_COL)?);
        let placed = Placed {
            label: row.label,
            qualified_name: row.qualified_name.clone(),
            class,
            invoked: invoked
                .get(&at)
                .map_or_else(Vec::new, |found| (*found).clone()),
        };
        Some((place, placed))
    });
    placed.collect()
}

/// What each function of `files` calls of its parameters, the last of two of
/// one name counting, as in Python's registry.
fn callable_params(files: &[PythonFile]) -> HashMap<String, Vec<(String, usize)>> {
    let mut known = HashMap::new();
    for file in files {
        for (place, invoked) in &file.invoked {
            let mut parameters: Vec<(String, usize)> = Vec::new();
            for Invoked { name, position, .. } in invoked {
                match parameters.iter_mut().find(|(held, _)| held == name) {
                    Some((_, held)) => *held = *position,
                    None => parameters.push((name.clone(), *position)),
                }
            }
            // The Module's row stands before the first registration's.
            known.insert(file.rows[place + 1].qualified_name.clone(), parameters);
        }
    }
    known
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
        let mut member_aliases: HashMap<String, Vec<String>> = HashMap::new();
        let mut abstract_methods = HashSet::new();
        let mut properties = Properties::default();
        for row in fold.files.iter().flat_map(|file| &file.rows) {
            let name = &row.qualified_name;
            let members = strings(row, NON_METHOD_MEMBERS);
            if !members.is_empty() {
                non_methods.insert(name.clone(), members.iter().cloned().collect());
            }
            for alias in strings(row, MEMBER_ALIASES) {
                let alias = format!("{}.{alias}", container_of(name));
                let targets = member_aliases.entry(alias).or_default();
                if !targets.contains(name) {
                    targets.push(name.clone());
                }
            }
            if row.label != Label::Method.name() {
                continue;
            }
            let decorators = strings(row, DECORATORS);
            if decorators.iter().any(|decorator| is_abstract(decorator)) {
                abstract_methods.insert(name.clone());
            }
            let is_property = (IS_PROPERTY, Value::Bool(true));
            properties.mark(name, row.properties.contains(&is_property), decorators);
        }
        let is_class = |name: &str| match fold.index.registry.label(name) {
            Some(own) => own == Label::Class,
            None => {
                let foreign = fold.foreign.get(name);
                foreign.is_some_and(|label| label == Label::Class.name())
            }
        };
        let each = fold.files.iter().flat_map(|file| {
            let named = |(below, held): &(String, Constructor)| {
                (format!("{}.{below}", file.module_qn), held.clone())
            };
            file.constructors.iter().map(named)
        });
        let constructors: HashMap<String, Constructor> =
            each.filter(|(class, _)| is_class(class)).collect();
        let kept = constructors.values().flat_map(|held| {
            let attributes = held.parameters.iter().map(|name| held.attribute(name));
            attributes.map(str::to_owned)
        });
        let places = fold
            .files
            .iter()
            .map(|file| (file.module_qn.clone(), places(file)))
            .collect();
        let digests = fold.files.iter();
        let digests = digests.map(|file| (file.path.clone(), file.digest.clone()));
        let linked = Linked {
            places,
            callable_params: callable_params(&fold.files),
            kept_attributes: kept.collect(),
            constructors,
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
            digests: digests.collect(),
            non_methods,
            member_aliases,
            abstract_methods,
            properties,
        };
        (linked, fold.files)
    }
}
