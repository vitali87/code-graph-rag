//! What the scopes around a caller hold where it is written
//! (`_js_ts_enclosing_class_params`): each function's parameters, and each
//! block's variables after its statements are read in order. Any statement
//! of the block may write a captured variable before the caller runs, so
//! one written again is of no known class.
//!
//! The callers of a file share the scopes around them, so what holds inside
//! each is kept.

use std::rc::Rc;

use tree_sitter::Node;

use super::locals::{declaration_of, declarators, FileScopes, Reading, Visible, DECLARATIONS};
use super::names::{Env, NameSet, UNKNOWN};
use super::nodes::unparenthesized;
use crate::engine::go::extract::named_children;
use crate::engine::js_ts::extract::kind_in;
use crate::engine::js_ts::syntax as sx;

/// The variables and type parameters a scope and those around it give what
/// is written in it.
#[derive(Clone, Default)]
pub struct Around {
    pub types: Rc<Env>,
    pub type_parameters: Rc<NameSet>,
}

impl<'t> FileScopes<'_, 't> {
    /// What holds around a node, outermost scope first.
    pub fn around(&self, node: Node<'t>) -> Rc<Around> {
        let mut entered = Vec::new();
        let mut inside = Rc::default();
        let mut current = self.parent(node);
        while let Some(here) = current {
            if let Some(known) = self.around.borrow().get(&here.id()) {
                inside = Rc::clone(known);
                break;
            }
            if self.is_scope(here) {
                entered.push(here);
            }
            current = self.parent(here);
        }
        while let Some(scope) = entered.pop() {
            inside = Rc::new(self.inside(scope, &inside));
            self.around
                .borrow_mut()
                .insert(scope.id(), Rc::clone(&inside));
        }
        inside
    }

    fn is_scope(&self, node: Node<'t>) -> bool {
        self.kinds.is_function(node)
            || kind_in(
                node,
                &[
                    sx::PROGRAM,
                    sx::STATEMENT_BLOCK,
                    sx::CATCH_CLAUSE,
                    sx::FOR_IN_STATEMENT,
                    sx::FOR_STATEMENT,
                ],
            )
            || node
                .child_by_field_name(sx::FIELD_TYPE_PARAMETERS)
                .is_some()
    }

    /// What holds in `scope`, where `outer` holds around it.
    fn inside(&self, scope: Node<'t>, outer: &Around) -> Around {
        let type_parameters = self.with_type_parameters(&outer.type_parameters, scope);
        let types = match scope.kind() {
            sx::PROGRAM => self.replayed(scope, &Around::default()),
            _ if self.kinds.is_function(scope) => {
                let mut types = Env::clone(&outer.types);
                types.extend(self.parameter_types(scope, &type_parameters));
                types
            }
            sx::STATEMENT_BLOCK => {
                let here = Around {
                    types: Rc::clone(&outer.types),
                    type_parameters: Rc::clone(&type_parameters),
                };
                self.replayed(scope, &here)
            }
            sx::CATCH_CLAUSE => {
                let mut types = Env::clone(&outer.types);
                types.extend(self.caught(scope).into_iter().map(|name| (name, UNKNOWN)));
                types
            }
            sx::FOR_IN_STATEMENT | sx::FOR_STATEMENT => {
                self.in_loop(scope, &outer.types, &type_parameters)
            }
            _ => {
                return Around {
                    types: Rc::clone(&outer.types),
                    type_parameters,
                }
            }
        };
        Around {
            types: Rc::new(types),
            type_parameters,
        }
    }

    /// The type parameters around a node with its own.
    pub fn with_type_parameters(&self, held: &Rc<NameSet>, node: Node<'t>) -> Rc<NameSet> {
        let own = self.type_parameters(node);
        if own.iter().all(|name| held.contains(name)) {
            return Rc::clone(held);
        }
        Rc::new(held.iter().copied().chain(own).collect())
    }

    fn in_loop(&self, scope: Node<'t>, outer: &Rc<Env>, type_parameters: &Rc<NameSet>) -> Env {
        let reading = Reading {
            local_types: None,
            outer: Rc::clone(outer),
            visible: Rc::new(Visible {
                entered: Rc::clone(outer),
                bound: Rc::new(self.loop_names(scope).into_iter().collect()),
            }),
            type_parameters: Rc::clone(type_parameters),
            reassigned: Rc::clone(&self.nothing),
            is_program: false,
        };
        let mut types = Env::clone(outer);
        types.extend(self.loop_types(scope, &reading, outer));
        types.extend(self.written(scope).iter().map(|name| (*name, UNKNOWN)));
        types
    }

    /// `_js_ts_replay_enclosing_block`: what a block's variables hold once
    /// its statements have run.
    fn replayed(&self, block: Node<'t>, outer: &Around) -> Env {
        let reading = Reading {
            local_types: None,
            outer: Rc::default(),
            visible: Rc::new(Visible {
                entered: Rc::clone(&outer.types),
                bound: self.bound(block, false),
            }),
            type_parameters: Rc::clone(&outer.type_parameters),
            reassigned: Rc::clone(&self.nothing),
            is_program: block.kind() == sx::PROGRAM,
        };
        let mut types = Env::clone(&outer.types);
        for statement in named_children(block).into_iter().filter_map(declaration_of) {
            self.replay_statement(statement, &reading, &mut types);
        }
        types.extend(self.written(block).iter().map(|name| (*name, UNKNOWN)));
        types
    }

    /// `_js_ts_replay_stmt_into_shadows`.
    fn replay_statement(&self, statement: Node<'t>, reading: &Reading<'_>, types: &mut Env) {
        if kind_in(statement, &DECLARATIONS) {
            for declarator in declarators(statement) {
                if let Some(value) = declarator.child_by_field_name(sx::FIELD_VALUE) {
                    self.replay_writes(value, reading, types);
                }
                let found = self.declarator_types(declarator, reading, types);
                types.extend(found);
            }
        } else if let Some(name) = self.declared_name(statement, reading.is_program) {
            types.insert(name, UNKNOWN);
        } else if statement.kind() == sx::EXPRESSION_STATEMENT {
            if let Some(expression) = statement.named_child(0) {
                self.replay_writes(expression, reading, types);
            }
        } else {
            types.extend(self.written(statement).iter().map(|name| (*name, UNKNOWN)));
        }
    }

    /// `_js_ts_apply_expr_writes`: an assignment's own effect, and any other
    /// write of an expression as one of no known class.
    fn replay_writes(&self, expression: Node<'t>, reading: &Reading<'_>, types: &mut Env) {
        let assignment = unparenthesized(Some(expression))
            .filter(|assignment| assignment.kind() == sx::ASSIGNMENT_EXPRESSION);
        let Some(assignment) = assignment else {
            types.extend(self.written(expression).iter().map(|name| (*name, UNKNOWN)));
            return;
        };
        if let Some(value) = assignment.child_by_field_name(sx::FIELD_RIGHT) {
            types.extend(self.written(value).iter().map(|name| (*name, UNKNOWN)));
        }
        let found = self.assigned_types(assignment, |name| reading.visible.holds(name), types);
        types.extend(found);
    }
}
