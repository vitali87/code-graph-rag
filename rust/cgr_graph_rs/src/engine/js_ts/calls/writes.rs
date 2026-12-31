//! The variables written under each node of a file
//! (`_js_ts_reassigned_names`): by an assignment, an update, a loop over an
//! outer variable or a `var`, in the node itself or in a function called or
//! handed to a call there, and not to a variable declared in between.
//!
//! Python walks each node it asks about; here one walk of the file, from
//! the leaves up, answers for all: a node's writes are its own and its
//! children's, less what each child's scope declares.

use std::collections::HashMap;
use std::rc::Rc;

use tree_sitter::Node;

use super::locals::{FileScopes, Kinds};
use super::names::{Name, NameSet};
use super::nodes::{preorder, unparenthesized};
use crate::engine::go::extract::{named_children, text};
use crate::engine::js_ts::syntax as sx;

/// What declares a loop's variable for each round alone.
const LET: &str = "let";

/// The names written under each node that writes any.
pub struct Writes {
    under: HashMap<usize, Rc<NameSet>>,
    nothing: Rc<NameSet>,
}

impl Writes {
    /// The writes of a file, functions and classes of `kinds` left to
    /// themselves.
    pub fn read(scopes: &FileScopes<'_, '_>, kinds: Kinds) -> Writes {
        let mut writes = Writes {
            under: HashMap::new(),
            nothing: Rc::clone(&scopes.nothing),
        };
        let nodes: Vec<Node<'_>> = preorder(scopes.typer.file.root)
            .filter(|node| node.named_child_count() > 0)
            .collect();
        for node in nodes.into_iter().rev() {
            let found = writes.of(node, scopes, kinds);
            if !found.is_empty() {
                writes.under.insert(node.id(), found);
            }
        }
        writes
    }

    pub fn under(&self, node: Node<'_>) -> &Rc<NameSet> {
        self.under.get(&node.id()).unwrap_or(&self.nothing)
    }

    /// The writes of a node whose children's are known.
    fn of<'t>(&self, node: Node<'t>, scopes: &FileScopes<'_, 't>, kinds: Kinds) -> Rc<NameSet> {
        let mut found: Vec<Rc<NameSet>> = Vec::new();
        let own: NameSet = own_writes(node, scopes).into_iter().collect();
        if !own.is_empty() {
            found.push(Rc::new(own));
        }
        for child in named_children(node) {
            found.extend(self.reaching(child, &[], scopes, kinds));
        }
        if node.kind() == sx::CALL_EXPRESSION {
            for callback in invoked(node, kinds) {
                let parameters = scopes.parameter_names(callback);
                let body = callback.child_by_field_name(sx::FIELD_BODY);
                found.extend(body.and_then(|body| self.reaching(body, &parameters, scopes, kinds)));
            }
        }
        united(found).unwrap_or_else(|| Rc::clone(&self.nothing))
    }

    /// The writes under `child` that reach out of it: none of a function's
    /// or a class's, nor one of a name its scope or `hidden` declares.
    fn reaching<'t>(
        &self,
        child: Node<'t>,
        hidden: &[Name],
        scopes: &FileScopes<'_, 't>,
        kinds: Kinds,
    ) -> Option<Rc<NameSet>> {
        let held = self.under.get(&child.id())?;
        if kinds.is_function(child) || kinds.is_class(child) {
            return None;
        }
        let mut declared = declared_by(child, scopes);
        declared.extend(hidden);
        if declared.iter().all(|name| !held.contains(name)) {
            return Some(Rc::clone(held));
        }
        let left = held
            .iter()
            .filter(|name| !declared.contains(name))
            .copied()
            .collect();
        Some(Rc::new(left))
    }
}

/// The union of the sets, the largest itself when it holds the others.
fn united(sets: Vec<Rc<NameSet>>) -> Option<Rc<NameSet>> {
    let largest = sets.iter().max_by_key(|set| set.len()).map(Rc::clone)?;
    let others = || sets.iter().filter(|set| !Rc::ptr_eq(set, &largest));
    if others().all(|set| set.is_subset(&largest)) {
        return Some(largest);
    }
    let mut union = NameSet::clone(&largest);
    for set in others() {
        union.extend(set.iter());
    }
    Some(Rc::new(union))
}

/// `_js_ts_record_reassigned`: what the node itself writes.
pub(super) fn own_writes<'t>(node: Node<'t>, scopes: &FileScopes<'_, 't>) -> Vec<Name> {
    match node.kind() {
        sx::ASSIGNMENT_EXPRESSION | sx::AUGMENTED_ASSIGNMENT_EXPRESSION => {
            scopes.field_pattern(node, sx::FIELD_LEFT)
        }
        sx::FOR_IN_STATEMENT if !declares_per_round(node, scopes) => {
            scopes.field_pattern(node, sx::FIELD_LEFT)
        }
        sx::UPDATE_EXPRESSION => {
            let target = node.child_by_field_name(sx::FIELD_ARGUMENT);
            scopes.identifier(target).into_iter().collect()
        }
        sx::VARIABLE_DECLARATION => scopes.declared(node, false),
        _ => Vec::new(),
    }
}

/// Whether a `for .. of` or `for .. in` declares its variable with `let` or
/// `const`.
fn declares_per_round<'t>(node: Node<'t>, scopes: &FileScopes<'_, 't>) -> bool {
    node.child_by_field_name(sx::FIELD_KIND)
        .map(|kind| text(kind, scopes.source()))
        .is_some_and(|kind| kind == LET || kind == sx::CONST)
}

/// `_js_ts_extend_reassigned_shadow`: the names a node declares for what is
/// under it.
pub(super) fn declared_by<'t>(node: Node<'t>, scopes: &FileScopes<'_, 't>) -> Vec<Name> {
    match node.kind() {
        sx::STATEMENT_BLOCK => scopes.bound(node, true).iter().copied().collect(),
        sx::FOR_IN_STATEMENT if declares_per_round(node, scopes) => scopes.loop_names(node),
        sx::FOR_STATEMENT => {
            let is_lexical = node
                .child_by_field_name(sx::FIELD_INITIALIZER)
                .is_some_and(|initializer| initializer.kind() == sx::LEXICAL_DECLARATION);
            if is_lexical {
                scopes.loop_names(node)
            } else {
                Vec::new()
            }
        }
        sx::CATCH_CLAUSE => scopes.caught(node),
        _ => Vec::new(),
    }
}

/// `_js_ts_invoked_callbacks`: the function a call calls as it is written,
/// and those it is handed.
fn invoked<'t>(call: Node<'t>, kinds: Kinds) -> Vec<Node<'t>> {
    let callee = unparenthesized(call.child_by_field_name(sx::FIELD_FUNCTION));
    let handed = call
        .child_by_field_name(sx::FIELD_ARGUMENTS)
        .map(named_children)
        .into_iter()
        .flatten()
        .map(|argument| unparenthesized(Some(argument)));
    std::iter::once(callee)
        .chain(handed)
        .flatten()
        .filter(|function| kinds.is_function(*function))
        .collect()
}
