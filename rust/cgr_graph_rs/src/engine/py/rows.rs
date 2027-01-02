//! What contains each of Python's definitions (docs/reports/
//! PHASE4_PYTHON.md, section 3, "The rows"; step 4b): the relationship rows
//! pass 2 and stage 6 write for a Python file beside its node rows
//! (`PythonFile::rows`), as `engine::go::rows` and `engine::js_ts::rows` build
//! theirs.
//!
//! - **CONTAINS_MODULE** from the Package, the Folder or the Project
//!   (`go::rows::Containers`).
//! - **DEFINES_METHOD** from a method's class.
//! - **DEFINES** from the module, or from the function right around a
//!   function or a class, which is found by the name that function asks for
//!   and not by the one it got: with two `def f`s in a module, what either
//!   holds is the first one's. Whether it registered is known once every file
//!   has (`resolve_deferred_parent_links`): the name may be another language's,
//!   and the function may have no node, as an `@overload` stub has none. Then
//!   the definition at the place an anonymous name spells is the parent, else
//!   the module.

use std::collections::HashMap;

use super::PythonFile;
use crate::engine::go::props::{NodeRow, MODULE};
use crate::engine::go::rows::{
    Containers, Endpoint, Relationship, CONTAINS_MODULE, DEFINES, DEFINES_METHOD,
};
use crate::engine::js_ts::rows::{member_relationship, RowInputs};
use crate::engine::merge::registry::last_part;
use crate::engine::merge::{Label, Registry};

#[cfg(test)]
mod tests;

/// What contains a definition, by the names its file gives.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Parent {
    Module,
    /// Its class, as registered.
    Class(String),
    /// The function right around it, by the name that one asks for.
    Function(String),
    /// The same, where a name spells the place of a function its file
    /// registered under another: the name asked for, and that one's label and
    /// name.
    Located(String, &'static str, String),
}

/// What an unnamed function's position name opens with
/// (`cs.PREFIX_ANONYMOUS`), and what parts it.
const ANONYMOUS: &str = "anonymous_";
const POSITION_SEPARATOR: char = '_';

/// The line from 1 and the column an `anonymous_<row>_<column>` name spells.
fn spelled(name: &str) -> Option<(usize, usize)> {
    let place = last_part(name).strip_prefix(ANONYMOUS)?;
    let (row, column) = place.split_once(POSITION_SEPARATOR)?;
    let number = |part: &str| -> Option<usize> {
        let digits = !part.is_empty() && part.bytes().all(|byte| byte.is_ascii_digit());
        digits.then(|| part.parse().ok()).flatten()
    };
    Some((number(row)?.checked_add(1)?, number(column)?))
}

/// Settle what of `row`'s `parent` its file alone knows: a function of the
/// row's own name is none (`_enclosing_function_parent`), and an anonymous
/// name finds the one of `rows` that starts at the place it spells, by
/// `places` (`_claimed_qn_for_anonymous_guess`).
pub fn located(
    parent: &mut Parent,
    row: &NodeRow,
    rows: &[NodeRow],
    places: &HashMap<(usize, usize), usize>,
) {
    let Parent::Function(name) = parent else {
        return;
    };
    if *name == row.qualified_name {
        *parent = Parent::Module;
        return;
    }
    let held = spelled(name).and_then(|place| places.get(&place));
    if let Some(held) = held.map(|at| &rows[*at]) {
        *parent = Parent::Located(
            std::mem::take(name),
            held.label,
            held.qualified_name.clone(),
        );
    }
}

/// Each of `files`' relationship rows: its Module's, then its definitions', in
/// the order of its node rows, then what declares each of its members. `registry` holds every definition of the run's
/// Python files, and `inputs.held` the labels of other languages' names.
pub fn relationships(
    registry: &Registry,
    files: &[PythonFile],
    inputs: &RowInputs<'_>,
) -> Vec<Vec<Relationship>> {
    let containers = Containers::new(
        inputs.root,
        inputs.project_name,
        inputs.elements,
        inputs.case,
    );
    let label = |name: &str| match registry.label(name) {
        Some(label) => Some(label.name()),
        None => inputs.held.get(name).map(String::as_str),
    };
    let of_file = |file: &PythonFile| {
        let module = Endpoint::named(MODULE, &file.module_qn);
        let contained = Relationship {
            start: containers.of(&file.path),
            rel_type: CONTAINS_MODULE,
            end: module.clone(),
            properties: None,
        };
        let defined = file.rows.iter().skip(1).zip(&file.parents);
        let defined = defined.map(|(row, parent)| {
            let (start, rel_type) = match parent {
                Parent::Module => (module.clone(), DEFINES),
                Parent::Class(class) => {
                    (Endpoint::named(Label::Class.name(), class), DEFINES_METHOD)
                }
                Parent::Function(name) => {
                    let found = label(name).map(|label| Endpoint::named(label, name));
                    (found.unwrap_or_else(|| module.clone()), DEFINES)
                }
                Parent::Located(name, held, qualified_name) => {
                    let found = label(name).map(|label| Endpoint::named(label, name));
                    let held = || Endpoint::named(held, qualified_name);
                    (found.unwrap_or_else(held), DEFINES)
                }
            };
            Relationship {
                start,
                rel_type,
                end: Endpoint::named(row.label, &row.qualified_name),
                properties: None,
            }
        });
        let declared = file.members.iter().map(member_relationship);
        let contained = std::iter::once(contained).chain(defined);
        contained.chain(declared).collect()
    };
    files.iter().map(of_file).collect()
}
