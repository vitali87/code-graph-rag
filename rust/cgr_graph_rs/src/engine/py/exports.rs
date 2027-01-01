//! Whether a Python definition is one other code can name
//! (`_python_exported` in `codebase_rag/parsers/export_detection.py`): never
//! one inside a function, else a name with no underscore in front, a dunder,
//! or one the module lists in its `__all__`.

use std::cell::OnceCell;
use std::collections::HashSet;

use tree_sitter::Node;

use super::literal::{string_value, Names};
use super::syntax as py;
use crate::engine::go::extract::{children, named_children, text};
use crate::trees::Preorder;

/// The name of the list a module gives its public names in
/// (`cs.PY_DUNDER_ALL`).
const DUNDER_ALL: &str = "__all__";
/// What adds to it (`cs.PY_DUNDER_ALL_MUTATORS`).
const DUNDER_ALL_MUTATORS: [&str; 2] = ["append", "extend"];
/// What a dunder's name starts and ends with, and a private one starts with.
const DUNDER: &str = "__";
const PRIVATE: &str = "_";
/// Module-level statements whose bodies still run at import
/// (`cs.PY_MODULE_LEVEL_BLOCKS`).
const MODULE_LEVEL_BLOCKS: [&str; 8] = [
    py::IF_STATEMENT,
    py::ELIF_CLAUSE,
    py::ELSE_CLAUSE,
    py::TRY_STATEMENT,
    py::EXCEPT_CLAUSE,
    py::FINALLY_CLAUSE,
    py::WITH_STATEMENT,
    py::BLOCK,
];

/// Where a definition is written, as its export is judged by it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Place {
    /// Inside a function or a lambda.
    pub in_function: bool,
    /// Inside a class.
    pub in_class: bool,
}

/// A module's exports: its `__all__`, read once a private name asks.
pub struct Exports<'r, 't> {
    root: Node<'t>,
    source: &'t [u8],
    names: &'r dyn Names,
    listed: OnceCell<HashSet<String>>,
}

impl<'r, 't> Exports<'r, 't> {
    pub fn new(root: Node<'t>, source: &'t [u8], names: &'r dyn Names) -> Self {
        Exports {
            root,
            source,
            names,
            listed: OnceCell::new(),
        }
    }

    /// `_python_exported` for a definition called `name` written at `place`.
    pub fn is_exported(&self, name: &str, place: Place) -> bool {
        if place.in_function {
            return false;
        }
        let dunder = name.starts_with(DUNDER) && name.ends_with(DUNDER);
        if dunder || !name.starts_with(PRIVATE) {
            return true;
        }
        !place.in_class
            && self
                .listed
                .get_or_init(|| dunder_all(self.root, self.source, self.names))
                .contains(name)
    }
}

/// `_python_dunder_all`: the names `__all__` may hold once the module has
/// run. A plain assignment at the top level replaces the list, unless it
/// reads the list it rebinds; one in a block may not run, so what it lists
/// is added.
fn dunder_all(root: Node<'_>, source: &[u8], names: &dyn Names) -> HashSet<String> {
    let mut listed = HashSet::new();
    // Each statement with whether it stands at the top level, the next last.
    let mut pending = inner(root, true);
    while let Some((statement, top_level)) = pending.pop() {
        if MODULE_LEVEL_BLOCKS.contains(&statement.kind()) {
            pending.extend(inner(statement, false));
        } else if statement.kind() == py::EXPRESSION_STATEMENT {
            for expression in named_children(statement) {
                let Some(added) = update(expression, source) else {
                    continue;
                };
                let replaces = top_level && expression.kind() == py::ASSIGNMENT;
                if replaces && !reads_dunder_all(added, source) {
                    listed.clear();
                }
                add_strings(added, source, names, &mut listed);
            }
        }
    }
    listed
}

/// The children of `scope`, the last first, each with `top_level`.
fn inner(scope: Node<'_>, top_level: bool) -> Vec<(Node<'_>, bool)> {
    let mut found: Vec<_> = children(scope)
        .into_iter()
        .map(|child| (child, top_level))
        .collect();
    found.reverse();
    found
}

/// Whether `node` is spelled `__all__`.
fn is_dunder_all(node: Node<'_>, source: &[u8]) -> bool {
    source[node.byte_range()] == *DUNDER_ALL.as_bytes()
}

/// `_dunder_all_update`: what holds the names an update of `__all__` lists;
/// None for any other expression.
fn update<'t>(expression: Node<'t>, source: &[u8]) -> Option<Node<'t>> {
    let field = |name| expression.child_by_field_name(name);
    match expression.kind() {
        py::ASSIGNMENT | py::AUGMENTED_ASSIGNMENT => {
            is_dunder_all(field(py::FIELD_LEFT)?, source).then_some(())?;
            field(py::FIELD_RIGHT)
        }
        py::CALL => {
            let function =
                field(py::FIELD_FUNCTION).filter(|function| function.kind() == py::ATTRIBUTE)?;
            let receiver = function.child_by_field_name(py::FIELD_OBJECT)?;
            let method = function.child_by_field_name(py::FIELD_ATTRIBUTE)?;
            let adds = DUNDER_ALL_MUTATORS.contains(&text(method, source).as_str());
            (is_dunder_all(receiver, source) && adds).then_some(())?;
            field(py::FIELD_ARGUMENTS)
        }
        _ => None,
    }
}

/// `_reads_dunder_all`: whether an expression reads `__all__` itself.
fn reads_dunder_all(node: Node<'_>, source: &[u8]) -> bool {
    Preorder::new(node).any(|node| node.kind() == py::IDENTIFIER && is_dunder_all(node, source))
}

/// `_string_values`: the value of each string literal under `node`; one that
/// is no constant names nothing.
fn add_strings(node: Node<'_>, source: &[u8], names: &dyn Names, listed: &mut HashSet<String>) {
    let mut walk = Preorder::new(node);
    while let Some(node) = walk.next() {
        if [py::STRING, py::CONCATENATED_STRING].contains(&node.kind()) {
            walk.skip_children();
            let literal = std::str::from_utf8(&source[node.byte_range()]).ok();
            listed.extend(literal.and_then(|literal| string_value(literal, names)));
        }
    }
}

#[cfg(test)]
mod tests;
