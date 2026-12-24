//! The rows of JS/TS's definitions (docs/reports/PHASE4_JSTS.md, section 3,
//! "The rows" and "Stage 6"; step 4b): what pass 2 writes for each JS/TS
//! file it re-parses, built from the engine's read and fold, for the run to
//! write at stage 6 in their place, as `engine::go::rows` builds Go's.
//!
//! - **The nodes**, in the order pass 2 writes them: the Module's, then each
//!   definition's (`extract`), each as pass 2 first writes it; then what it
//!   writes again, without the file's paths: the Module with its
//!   `unresolved_specifiers` once the imports pass filled them, and each
//!   function a direct `module.exports = function` exports, with
//!   `is_exported` alone (`_finalise_direct_module_exports`). The engine's
//!   rows hold the second write merged into the first, as the store does;
//!   the first is given back what it held before.
//! - **CONTAINS_MODULE** from the Package, Folder or Project, as for Go
//!   (`go::rows::Containers`).
//! - **What contains each definition**, as pass 2 decided when it
//!   registered it (`extract::Containment`): DEFINES from the module and
//!   DEFINES_METHOD from a member's class at once; and the deferred DEFINES
//!   as `resolve_deferred_parent_links` resolves them at the end of stage 6,
//!   against the run's registry: the parent pass 2 guessed, under the label
//!   the registry holds it with, other languages' names included; else the
//!   function written around a prototype member; else the definition the
//!   anonymous name the guess spells starts; else the module.
//! - **The module extras' edges**: each prototype link's INHERITS with
//!   where its parent is written, and each CALLS an invoked direct export
//!   makes at load.
//! - **The members** (step 4c), where the capture groups ask for them: each
//!   function's and method's Parameter nodes with HAS_PARAMETER and its
//!   place, each class's and interface's Field nodes with HAS_FIELD, and
//!   each TypeScript enum's EnumVariant nodes with HAS_VARIANT and its
//!   place, after the definitions' rows (`facts`).
//! - **What pass 2 queues for after stage 6** (`facts::Pending`): each
//!   function's and method's type facts, each parameter's and field's
//!   declared type, and the file's IMPORTS entries from its import tables,
//!   each in Python's order.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use super::extract::{Containment, Location, Span};
use super::extras::Site;
use super::facts::{self, Member, Pending};
use super::fold::Folded;
use crate::engine::go::calls::walk::{CALLS, KEY_COL, KEY_END_COL, KEY_END_LINE, KEY_LINE};
use crate::engine::go::props::{NodeRow, Value, IS_EXPORTED, MODULE};
use crate::engine::go::rows::{
    Containers, Endpoint, Relationship, CONTAINS_MODULE, DEFINES, DEFINES_METHOD,
};
use crate::engine::merge::registry::last_part;
use crate::engine::merge::ProjectIndex;
use crate::engine::structure::CaseTable;

#[cfg(test)]
mod tests;

/// `cs.NodeLabel.FUNCTION`, `cs.RelationshipType.INHERITS` and
/// `cs.KEY_UNRESOLVED_SPECIFIERS`.
pub const FUNCTION: &str = "Function";
pub const INHERITS: &str = "INHERITS";
pub const UNRESOLVED_SPECIFIERS: &str = "unresolved_specifiers";

/// The graph's names the rows carry beyond Go's definition rows, each as
/// `(name in codebase_rag/constants, value)`, which the Python suite holds
/// to the constants.
pub const NAMES: &[(&str, &str)] = &[
    ("FUNCTION", FUNCTION),
    ("INHERITS", INHERITS),
    ("CALLS", CALLS),
    ("KEY_UNRESOLVED_SPECIFIERS", UNRESOLVED_SPECIFIERS),
    ("KEY_IS_EXPORTED", IS_EXPORTED),
    ("KEY_LINE", KEY_LINE),
    ("KEY_COL", KEY_COL),
    ("KEY_END_LINE", KEY_END_LINE),
    ("KEY_END_COL", KEY_END_COL),
    ("PREFIX_ANONYMOUS", ANONYMOUS),
];

/// What an unnamed function's position name opens with
/// (`cs.PREFIX_ANONYMOUS`), and what parts it.
const ANONYMOUS: &str = "anonymous_";
const POSITION_SEPARATOR: char = '_';

/// One JS/TS file's rows: its node rows as pass 2 first writes them, its
/// members' among them, the nodes it writes again with a property or two,
/// and its relationship rows, each list in pass 2's order; and, for its
/// language and module, what its pass 2 queues for after stage 6.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileRows {
    pub path: String,
    pub language: String,
    pub module_qn: String,
    pub nodes: Vec<NodeRow>,
    pub updates: Vec<NodeRow>,
    pub relationships: Vec<Relationship>,
    pub pending: Pending,
}

/// What the rows read besides the fold: the repository's root and project,
/// the structure map as `(folder from the root, its package's qualified
/// name or None)` with `.` for the root, the label Python's registry holds
/// each name of another language under a JS/TS module's name with, and
/// `case`, where the running Python's paths compare without case.
pub struct RowInputs<'a> {
    pub root: &'a Path,
    pub project_name: &'a str,
    pub elements: &'a [(String, Option<String>)],
    pub held: &'a HashMap<String, String>,
    pub case: Option<&'a CaseTable>,
}

/// The rows of each folded file of `paths` (from the root), in walk order.
pub fn rows(
    index: &ProjectIndex,
    files: &[Folded],
    inputs: &RowInputs<'_>,
    paths: &HashSet<String>,
) -> Vec<FileRows> {
    let parents = Parents {
        index,
        held: inputs.held,
        containers: Containers::new(
            inputs.root,
            inputs.project_name,
            inputs.elements,
            inputs.case,
        ),
    };
    files
        .iter()
        .filter(|file| paths.contains(&file.path))
        .map(|file| parents.file_rows(file))
        .collect()
}

/// A row as pass 2 first wrote it, before a direct export marked it: the
/// mark as it held it, or none.
fn unmarked(row: &NodeRow, was: Option<&Value>) -> NodeRow {
    let mut row = row.clone();
    match was {
        Some(value) => {
            for (key, held) in row.properties.iter_mut() {
                if *key == IS_EXPORTED {
                    *held = value.clone();
                }
            }
        }
        None => row.properties.retain(|(key, _)| *key != IS_EXPORTED),
    }
    row
}

/// What declares a member (`emit_declared_parameters`,
/// `emit_declared_fields`, `emit_declared_variants`), with the place the
/// first and last pass.
fn member_relationship(member: &Member) -> Relationship {
    let (rel_type, properties) = member.edge.relationship();
    Relationship {
        start: Endpoint::named(member.owner_label, &member.owner_qn),
        rel_type,
        end: Endpoint::named(member.row.label, &member.row.qualified_name),
        properties,
    }
}

/// A site as `node_site_properties` writes it.
fn site_properties((line, col, end_line, end_col): Site) -> Vec<(&'static str, Value)> {
    vec![
        (KEY_LINE, Value::Number(line)),
        (KEY_COL, Value::Number(col)),
        (KEY_END_LINE, Value::Number(end_line)),
        (KEY_END_COL, Value::Number(end_col)),
    ]
}

/// The lookups a parent is resolved by: the run's registry, JS/TS's from
/// the fold and other languages' names from Python's, and the structure
/// map.
struct Parents<'a> {
    index: &'a ProjectIndex,
    held: &'a HashMap<String, String>,
    containers: Containers<'a>,
}

impl Parents<'_> {
    fn file_rows(&self, file: &Folded) -> FileRows {
        let extracted = &file.extracted;
        let extras = &extracted.extras;
        let before: HashMap<usize, Option<&Value>> = extras
            .unmarked
            .iter()
            .map(|(at, was)| (*at, was.as_ref()))
            .collect();
        let nodes = extracted
            .rows
            .iter()
            .enumerate()
            .map(|(at, row)| match before.get(&at) {
                Some(was) => unmarked(row, *was),
                None => row.clone(),
            })
            .chain(extracted.members.iter().map(|member| member.row.clone()))
            .collect();
        let mut updates = vec![NodeRow::new(
            MODULE,
            &file.module_qn,
            vec![(
                UNRESOLVED_SPECIFIERS,
                Value::List(file.imports.unresolved.clone()),
            )],
        )];
        updates.extend(extras.exported.iter().map(|(label, qualified_name)| {
            NodeRow::new(
                label,
                qualified_name,
                vec![(IS_EXPORTED, Value::Bool(true))],
            )
        }));
        let module = Endpoint::named(MODULE, &file.module_qn);
        let mut relationships = Vec::with_capacity(
            extracted.containment.len()
                + extracted.members.len()
                + extras.prototype_links.len()
                + extras.load_calls.len()
                + 1,
        );
        relationships.push(Relationship {
            start: self.containers.of(&file.path),
            rel_type: CONTAINS_MODULE,
            end: module.clone(),
            properties: None,
        });
        for (row, containment) in extracted.rows.iter().skip(1).zip(&extracted.containment) {
            let (start, rel_type) = self.of(&file.module_qn, &extracted.locations, containment);
            relationships.push(Relationship {
                start,
                rel_type,
                end: Endpoint::named(row.label, &row.qualified_name),
                properties: None,
            });
        }
        relationships.extend(extracted.members.iter().map(member_relationship));
        relationships.extend(extras.prototype_links.iter().map(|link| Relationship {
            start: Endpoint::named(FUNCTION, &link.child),
            rel_type: INHERITS,
            end: Endpoint::named(FUNCTION, &link.parent),
            properties: Some(site_properties(link.site)),
        }));
        relationships.extend(extras.load_calls.iter().map(|(label, qualified_name)| {
            Relationship {
                start: module.clone(),
                rel_type: CALLS,
                end: Endpoint::named(label, qualified_name),
                properties: None,
            }
        }));
        let pending = Pending {
            imports: facts::pending_imports(&file.imports),
            ..extracted.pending.clone()
        };
        FileRows {
            path: file.path.clone(),
            language: file.language.clone(),
            module_qn: file.module_qn.clone(),
            nodes,
            updates,
            relationships,
            pending,
        }
    }

    /// The label the run's registry holds `qualified_name` with: JS/TS's
    /// from the fold, another language's from Python's registry.
    fn label(&self, qualified_name: &str) -> Option<&str> {
        match self.index.registry.entry(qualified_name) {
            Some(label) => Some(label.name()),
            None => self.held.get(qualified_name).map(String::as_str),
        }
    }

    /// What contains a definition of `module_qn`, and by what edge.
    fn of(
        &self,
        module_qn: &str,
        locations: &HashMap<Span, Location>,
        containment: &Containment,
    ) -> (Endpoint, &'static str) {
        match containment {
            Containment::Module => (Endpoint::named(MODULE, module_qn), DEFINES),
            Containment::Member {
                label,
                qualified_name,
            } => (Endpoint::named(label, qualified_name), DEFINES_METHOD),
            Containment::Deferred {
                qualified_name,
                fallback,
            } => self.deferred(module_qn, locations, qualified_name, fallback.as_ref()),
        }
    }

    /// `resolve_deferred_parent_links`: the parent guessed, registered,
    /// under its label; else the registered fallback, under the label pass
    /// 2 guessed for it; else the definition the anonymous name the guess
    /// spells starts; else the module.
    fn deferred(
        &self,
        module_qn: &str,
        locations: &HashMap<Span, Location>,
        parent_qn: &str,
        fallback: Option<&(&'static str, String)>,
    ) -> (Endpoint, &'static str) {
        if let Some(label) = self.label(parent_qn) {
            return (Endpoint::named(label, parent_qn), DEFINES);
        }
        if let Some((label, fallback_qn)) =
            fallback.filter(|(_, fallback_qn)| self.label(fallback_qn).is_some())
        {
            return (Endpoint::named(label, fallback_qn), DEFINES);
        }
        if let Some(location) = self.claimed(locations, parent_qn) {
            return (
                Endpoint::named(location.kind.label(), &location.qualified_name),
                DEFINES,
            );
        }
        (Endpoint::named(MODULE, module_qn), DEFINES)
    }

    /// `_claimed_qn_for_anonymous_guess`: the registered definition an
    /// `anonymous_<row>_<column>` name's position landed under in its file.
    fn claimed<'l>(
        &self,
        locations: &'l HashMap<Span, Location>,
        parent_qn: &str,
    ) -> Option<&'l Location> {
        let spelled = last_part(parent_qn).strip_prefix(ANONYMOUS)?;
        let parts: Vec<&str> = spelled.split(POSITION_SEPARATOR).collect();
        let [row, column] = parts.as_slice() else {
            return None;
        };
        let number = |part: &str| -> Option<usize> {
            let digits = !part.is_empty() && part.chars().all(|c| c.is_ascii_digit());
            digits.then(|| part.parse().ok()).flatten()
        };
        let location = locations.get(&(number(row)? + 1, number(column)?))?;
        self.label(&location.qualified_name)?;
        Some(location)
    }
}
