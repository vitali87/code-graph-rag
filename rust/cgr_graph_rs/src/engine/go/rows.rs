//! The relationship rows of Go's definitions (docs/reports/PHASE3_GO.md,
//! section 3, "The rows"): what contains each Go file's Module and each of
//! its definitions, as pass 2 and stage 6 write it, from the index the
//! engine folded, for the run to write in their place.
//!
//! - **CONTAINS_MODULE** (`_ingest_module_node`): from the Package the
//!   structure map names for the file's folder, the root's included; else
//!   from the Folder, by its resolved path; else, at the root, from the
//!   Project.
//! - **DEFINES** from the module to a definition at the file's level, and
//!   **DEFINES_METHOD** from an interface to each of its method specs, as
//!   pass 2 writes them at once (`_method_container_label`).
//! - The deferred ones, as `resolve_deferred_parent_links` resolves them at
//!   the end of stage 6: a receiver method's **DEFINES_METHOD** from the
//!   type stage 6 placed it under, by the label the registry holds that
//!   name with; and **DEFINES** to a type or function declared inside a
//!   function or method, from that declaration, read back by its start for
//!   a receiver method (the location stage 6 records) and by the name
//!   Python rebuilds for any other. A parent the registry does not hold,
//!   where the anonymous name it spells starts no definition either, leaves
//!   the child to its module, by DEFINES.
//!
//! - **HAS_PARAMETER** from a function or method to each Parameter, with
//!   its place, and **HAS_FIELD** from a type to each Field, where the
//!   capture groups ask for them (`facts`), after the file's containment.
//!
//! The registry they read is the run's one registry: Go's names are the
//! index's, and what other languages hold under a Go module's name comes
//! from the run, as for the link (`go_engine.other_definitions`).

use std::collections::HashMap;
use std::ffi::OsString;
use std::path::Path;

use super::extract::{ANONYMOUS, POSITION_SEPARATOR};
use super::facts::{Member, Pending, HAS_FIELD, HAS_PARAMETER, INDEX};
use super::props::{Enclosing, Properties, Value, MODULE};
use crate::engine::discover::ROOT_DIR_KEY;
use crate::engine::merge::registry::last_part;
use crate::engine::merge::{Label, ProjectIndex};
use crate::engine::rows::{ABSOLUTE_PATH, FOLDER, NAME, PACKAGE, PROJECT, QUALIFIED_NAME};
use crate::engine::state::resolve;
use crate::engine::structure::{fold, posix, CaseTable};

#[cfg(test)]
mod tests;

/// `cs.RelationshipType.CONTAINS_MODULE`, `DEFINES` and `DEFINES_METHOD`.
pub const CONTAINS_MODULE: &str = "CONTAINS_MODULE";
pub const DEFINES: &str = "DEFINES";
pub const DEFINES_METHOD: &str = "DEFINES_METHOD";

/// The graph's names the relationship rows carry, each as `(name in
/// codebase_rag/constants, value)`, which the Python suite holds to the
/// constants.
pub const NAMES: &[(&str, &str)] = &[
    ("MODULE", MODULE),
    ("PACKAGE", PACKAGE),
    ("FOLDER", FOLDER),
    ("PROJECT", PROJECT),
    ("METHOD", METHOD),
    ("INTERFACE", INTERFACE),
    ("CONTAINS_MODULE", CONTAINS_MODULE),
    ("DEFINES", DEFINES),
    ("DEFINES_METHOD", DEFINES_METHOD),
    ("KEY_QUALIFIED_NAME", QUALIFIED_NAME),
    ("KEY_NAME", NAME),
    ("KEY_ABSOLUTE_PATH", ABSOLUTE_PATH),
    ("ROOT_DIR_KEY", ROOT_DIR_KEY),
    ("PREFIX_ANONYMOUS", ANONYMOUS),
];

/// `cs.NodeLabel.METHOD` and `INTERFACE`, as the registry spells them.
const METHOD: &str = "Method";
const INTERFACE: &str = "Interface";
/// Between the parts of a path from the root.
const SLASH: char = '/';
/// Between a qualified name's parts (`cs.SEPARATOR_DOT`).
const DOT: char = '.';

/// What contains a definition, as the fold and stage 6 leave it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Parent {
    /// Its module: a definition at its file's level.
    Module,
    /// The interface it is a method spec of, by its qualified name.
    Interface(String),
    /// The type stage 6 placed a receiver method under, by its qualified
    /// name, whether or not one is registered there.
    Container(String),
    /// The function or method it is declared in.
    Enclosing(Enclosing),
}

/// A definition and what contains it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Child {
    pub label: Label,
    pub qualified_name: String,
    pub parent: Parent,
}

/// A Go file's module and its definitions, in the order of its node rows;
/// its parameters and fields, with what declares each; what its pass 2
/// queues for after stage 6; and what its receiver methods queue at stage
/// 6, in the order they were placed (`facts`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Contained {
    pub module_qn: String,
    pub children: Vec<Child>,
    pub members: Vec<Member>,
    pub pending: Pending,
    pub receivers: Pending,
}

/// A node as an edge names it: its label, its key and the key's value
/// (`NodeIdentifier`). A value is a name, or a folder's path, which keeps
/// its own bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Endpoint {
    pub label: String,
    pub key: &'static str,
    pub value: OsString,
}

impl Endpoint {
    /// A node by its label and qualified name.
    pub fn named(label: &str, qualified_name: &str) -> Endpoint {
        Endpoint {
            label: label.to_owned(),
            key: QUALIFIED_NAME,
            value: OsString::from(qualified_name),
        }
    }
}

/// A relationship row: `start -[rel_type]-> end`, with the properties
/// Python passes it, when it passes any.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Relationship {
    pub start: Endpoint,
    pub rel_type: &'static str,
    pub end: Endpoint,
    pub properties: Option<Properties>,
}

/// What the rows read besides the index: the repository's root and
/// project, the structure map as `(folder from the root, its package's
/// qualified name or None)` with `.` for the root, what other languages
/// hold in the run's registry under a Go module's name as `(qualified name,
/// label)`, and `case`, where the running Python's paths compare without
/// case.
pub struct RowInputs<'a> {
    pub root: &'a Path,
    pub project_name: &'a str,
    pub elements: &'a [(String, Option<String>)],
    pub others: &'a [(String, String)],
    pub case: Option<&'a CaseTable>,
}

/// Each of `paths`' relationship rows, in order: its Module's containment,
/// then its definitions', in the order of its node rows, then what
/// declares each of its members; none for a file whose rows the index did
/// not read.
pub fn relationships(
    index: &ProjectIndex,
    inputs: &RowInputs<'_>,
    paths: &[String],
) -> Vec<Vec<Relationship>> {
    let parents = Parents::new(index, inputs);
    paths
        .iter()
        .map(|path| {
            let Some(contained) = index.go.containment.get(path) else {
                return Vec::new();
            };
            let module = Endpoint::named(MODULE, &contained.module_qn);
            let mut rows =
                Vec::with_capacity(contained.children.len() + contained.members.len() + 1);
            rows.push(Relationship {
                start: parents.containers.of(path),
                rel_type: CONTAINS_MODULE,
                end: module,
                properties: None,
            });
            for child in &contained.children {
                let (start, rel_type) = parents.of(&contained.module_qn, child);
                rows.push(Relationship {
                    start,
                    rel_type,
                    end: Endpoint::named(child.label.name(), &child.qualified_name),
                    properties: None,
                });
            }
            rows.extend(contained.members.iter().map(member_relationship));
            rows
        })
        .collect()
}

/// What declares a member: `emit_declared_parameters` passes a parameter's
/// place as the edge's properties, `emit_declared_fields` passes none.
fn member_relationship(member: &Member) -> Relationship {
    let (rel_type, properties) = match member.index {
        Some(index) => (HAS_PARAMETER, Some(vec![(INDEX, Value::Number(index))])),
        None => (HAS_FIELD, None),
    };
    Relationship {
        start: Endpoint::named(member.owner_label.name(), &member.owner_qn),
        rel_type,
        end: Endpoint::named(member.row.label, &member.row.qualified_name),
        properties,
    }
}

/// What contains a module (`_ingest_module_node`), by the run's structure
/// map: the Package it names for the module's folder, the root's included;
/// else the Folder, by its resolved path; else, at the root, the Project.
/// Every language's Module is contained so.
pub struct Containers<'a> {
    root: &'a Path,
    project_name: &'a str,
    case: Option<&'a CaseTable>,
    packages: HashMap<String, Option<&'a str>>,
}

impl<'a> Containers<'a> {
    /// The containers of a run under `root`, its structure map `elements`
    /// as `(folder from the root, its package's qualified name or None)`
    /// with `.` for the root, its paths compared without case under
    /// `case`.
    pub fn new(
        root: &'a Path,
        project_name: &'a str,
        elements: &'a [(String, Option<String>)],
        case: Option<&'a CaseTable>,
    ) -> Containers<'a> {
        Containers {
            root,
            project_name,
            case,
            packages: elements
                .iter()
                .map(|(key, qn)| (fold(key, case), qn.as_deref()))
                .collect(),
        }
    }

    /// What contains the module of the file at `rel_path`.
    pub fn of(&self, rel_path: &str) -> Endpoint {
        let folder = rel_path
            .rfind(SLASH)
            .map_or(ROOT_DIR_KEY, |at| &rel_path[..at]);
        match self.packages.get(&fold(folder, self.case)) {
            Some(Some(qn)) if !qn.is_empty() => Endpoint::named(PACKAGE, qn),
            _ if folder != ROOT_DIR_KEY => Endpoint {
                label: FOLDER.to_owned(),
                key: ABSOLUTE_PATH,
                value: posix(&resolve(&self.root.join(folder))),
            },
            _ => Endpoint {
                label: PROJECT.to_owned(),
                key: NAME,
                value: OsString::from(self.project_name),
            },
        }
    }
}

/// The lookups a parent is resolved by: the run's registry, Go's from the
/// index and the rest from `others`, the stage 6 locations, and the
/// structure map.
struct Parents<'a> {
    index: &'a ProjectIndex,
    others: HashMap<&'a str, &'a str>,
    containers: Containers<'a>,
}

impl<'a> Parents<'a> {
    fn new(index: &'a ProjectIndex, inputs: &'a RowInputs<'a>) -> Parents<'a> {
        Parents {
            index,
            others: inputs
                .others
                .iter()
                .map(|(qn, label)| (qn.as_str(), label.as_str()))
                .collect(),
            containers: Containers::new(
                inputs.root,
                inputs.project_name,
                inputs.elements,
                inputs.case,
            ),
        }
    }

    /// The label the run's registry holds `qualified_name` with.
    fn label(&self, qualified_name: &str) -> Option<&str> {
        match self.index.registry.label(qualified_name) {
            Some(label) => Some(label.name()),
            None => self.others.get(qualified_name).copied(),
        }
    }

    /// What contains `child` of the module `module_qn`, and by what edge.
    fn of(&self, module_qn: &str, child: &Child) -> (Endpoint, &'static str) {
        match &child.parent {
            Parent::Module => (Endpoint::named(MODULE, module_qn), DEFINES),
            // `_method_container_label`: the interface's registered label,
            // unless a method holds its name.
            Parent::Interface(interface) => {
                let label = self
                    .label(interface)
                    .filter(|label| *label != METHOD)
                    .unwrap_or(INTERFACE);
                (Endpoint::named(label, interface), DEFINES_METHOD)
            }
            Parent::Container(container) => self.deferred(module_qn, container, DEFINES_METHOD),
            Parent::Enclosing(Enclosing::Receiver(line, column)) => {
                // `_recorded_parent_at_span`: the method stage 6 placed at
                // the declaration's start, which every named receiver
                // method has.
                match self.located(module_qn, *line, *column) {
                    Some((label, qn)) => (Endpoint::named(label, qn), DEFINES),
                    None => (Endpoint::named(MODULE, module_qn), DEFINES),
                }
            }
            Parent::Enclosing(Enclosing::Declaration { scope, name }) => {
                let mut identity = module_qn.to_owned();
                for part in scope.iter().chain([name]) {
                    identity.push(DOT);
                    identity.push_str(part);
                }
                // A declaration named as the child is no parent of it
                // (`_enclosing_function_parent`).
                if identity == child.qualified_name {
                    (Endpoint::named(MODULE, module_qn), DEFINES)
                } else {
                    self.deferred(module_qn, &identity, DEFINES)
                }
            }
        }
    }

    /// `resolve_deferred_parent_links` for a parent asked for by name: the
    /// registered one under its label, else the definition the anonymous
    /// name it spells starts at, else the module.
    fn deferred(
        &self,
        module_qn: &str,
        parent_qn: &str,
        rel_type: &'static str,
    ) -> (Endpoint, &'static str) {
        if let Some(label) = self.label(parent_qn) {
            return (Endpoint::named(label, parent_qn), rel_type);
        }
        if let Some((label, qn)) = self.claimed(module_qn, parent_qn) {
            return (Endpoint::named(label, qn), DEFINES);
        }
        (Endpoint::named(MODULE, module_qn), DEFINES)
    }

    /// `_claimed_qn_for_anonymous_guess`: an `anonymous_<row>_<column>`
    /// name's registered definition at that row and column.
    fn claimed(&self, module_qn: &str, parent_qn: &str) -> Option<(&str, &str)> {
        let spelled = last_part(parent_qn).strip_prefix(ANONYMOUS)?;
        let parts: Vec<&str> = spelled.split(POSITION_SEPARATOR).collect();
        let [row, column] = parts.as_slice() else {
            return None;
        };
        let number = |part: &str| -> Option<usize> {
            let digits = !part.is_empty() && part.chars().all(|c| c.is_ascii_digit());
            digits.then(|| part.parse().ok()).flatten()
        };
        self.located(module_qn, number(row)? + 1, number(column)?)
    }

    /// The registered definition the index records at a position of
    /// `module_qn`, with its label.
    fn located(&self, module_qn: &str, line: usize, column: usize) -> Option<(&str, &str)> {
        let location = self
            .index
            .go
            .locations
            .get(&(module_qn.to_owned(), line, column))?;
        self.label(&location.qualified_name)?;
        Some((location.label.name(), location.qualified_name.as_str()))
    }
}
