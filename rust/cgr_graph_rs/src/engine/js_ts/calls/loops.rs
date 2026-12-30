//! What a loop's variable holds (`_js_ts_for_loop_bindings`): the class of
//! an iterable's elements, when it is an array of constructions, a variable
//! typed as an array, or a call to a function or a class's method that
//! hands back either.

use std::collections::HashMap;
use std::rc::Rc;

use tree_sitter::Node;

use super::locals::{
    declaration_of, declarators, FileScopes, Kinds, Reading, DECLARATIONS, JAVASCRIPT_CLASSES,
};
use super::names::{Env, Name, NameSet, UNKNOWN};
use super::nodes::{method_call, unparenthesized, DOT, FUNCTION_VALUES, HOISTED, SELF_NAMED};
use super::types::{container_element, member_of};
use crate::engine::go::extract::{named_children, text};
use crate::engine::js_ts::extract::kind_in;
use crate::engine::js_ts::syntax as sx;

/// What a scope binds a name to, for a call by it.
#[derive(Clone, Copy)]
pub enum Binding<'t> {
    Nothing,
    /// A variable, or more functions than one.
    Unreadable,
    Function(Node<'t>),
    /// A function a constant is, there from the end of its declaration on.
    Constant(Node<'t>, usize),
}

/// What a block binds each name to.
pub type BlockBindings<'t> = HashMap<Name, Binding<'t>>;

impl<'t> FileScopes<'_, 't> {
    /// `_js_ts_for_loop_bindings`: what a loop's own variables hold in it.
    pub fn loop_types(&self, node: Node<'t>, reading: &Reading<'_>, types: &Env) -> Env {
        let mut found = Env::new();
        if node.kind() == sx::FOR_IN_STATEMENT {
            found.extend(
                self.loop_names(node)
                    .into_iter()
                    .map(|name| (name, UNKNOWN)),
            );
            let walked = self.identifier(node.child_by_field_name(sx::FIELD_LEFT));
            if let Some(name) = walked.filter(|_| self.walks_values(node)) {
                let right = node.child_by_field_name(sx::FIELD_RIGHT);
                found.insert(name, self.element_class(right, reading, types));
            }
            return found;
        }
        let initializer = node
            .child_by_field_name(sx::FIELD_INITIALIZER)
            .filter(|initializer| {
                node.kind() == sx::FOR_STATEMENT && kind_in(*initializer, &DECLARATIONS)
            });
        for declarator in initializer.into_iter().flat_map(declarators) {
            let bound = self.declarator_types(declarator, reading, &found);
            found.extend(bound);
        }
        found
    }

    /// Whether a loop is a `for .. of`.
    pub fn walks_values(&self, node: Node<'t>) -> bool {
        node.child_by_field_name(sx::FIELD_OPERATOR)
            .is_some_and(|operator| text(operator, self.source()) == sx::OF)
    }

    /// `_js_ts_for_of_iterable_class_type`.
    fn element_class(
        &self,
        iterable: Option<Node<'t>>,
        reading: &Reading<'_>,
        types: &Env,
    ) -> Name {
        let Some(iterable) = unparenthesized(iterable) else {
            return UNKNOWN;
        };
        match iterable.kind() {
            sx::ARRAY => self.array_class(Some(iterable), |name| reading.visible.holds(name)),
            sx::CALL_EXPRESSION => self.called_elements(iterable, reading),
            sx::IDENTIFIER => {
                let Some(name) = self.identifier(Some(iterable)) else {
                    return UNKNOWN;
                };
                let held = types.get(&name).copied().filter(|held| *held != UNKNOWN);
                let held = held
                    .or_else(|| self.local_type(name, reading))
                    .map(|held| self.names.text(held));
                container_element(held.as_deref()).map_or(UNKNOWN, |element| {
                    self.class_named(element, Some(&reading.type_parameters), Some(iterable))
                })
            }
            _ => UNKNOWN,
        }
    }

    /// `_js_ts_array_elem_class_type`: the one class every element of an
    /// array literal constructs.
    pub fn array_class(&self, array: Option<Node<'t>>, hides: impl Fn(Name) -> bool) -> Name {
        let elements = unparenthesized(array)
            .filter(|array| array.kind() == sx::ARRAY)
            .map(named_children)
            .unwrap_or_default();
        let mut classes = elements
            .into_iter()
            .map(|element| self.constructed(Some(element), &hides));
        let first = classes.next().unwrap_or(UNKNOWN);
        if classes.all(|class| class == first) {
            first
        } else {
            UNKNOWN
        }
    }

    /// `_js_ts_call_iterable_class_type`.
    fn called_elements(&self, call: Node<'t>, reading: &Reading<'_>) -> Name {
        let Some(callee) = unparenthesized(call.child_by_field_name(sx::FIELD_FUNCTION)) else {
            return UNKNOWN;
        };
        if callee.kind() == sx::MEMBER_EXPRESSION {
            return self.method_elements(callee, reading).unwrap_or(UNKNOWN);
        }
        self.identifier(Some(callee))
            .and_then(|name| self.visible_function(call, name, reading))
            .map_or(UNKNOWN, |function| self.called_function_elements(function))
    }

    /// `returned_elements` of a function of this file, read once for all its
    /// callers.
    fn called_function_elements(&self, function: Node<'t>) -> Name {
        if let Some(known) = self.elements.borrow().get(&function.id()) {
            return *known;
        }
        let found = self.returned_elements(function);
        self.elements.borrow_mut().insert(function.id(), found);
        found
    }

    /// `_js_ts_member_iterable_method`: what `Class.method()` hands back,
    /// read in the file that declares the class.
    fn method_elements(&self, callee: Node<'t>, reading: &Reading<'_>) -> Option<Name> {
        let object = unparenthesized(callee.child_by_field_name(sx::FIELD_OBJECT));
        let name = self.identifier(object)?;
        if reading.visible.holds(name)
            || reading.outer.contains_key(&name)
            || reading.reassigned.contains(&name)
        {
            return None;
        }
        let called = method_call(callee, self.source())?;
        let (class, method) = called.split_once(DOT)?;
        if method.contains(DOT) {
            return None;
        }
        let class_qn = self
            .typer
            .class_named(class)
            .filter(|class| !class.is_empty())?;
        let (there, node) = self.typer.method_node(&member_of(&class_qn, method))?;
        Some(FileScopes::new(there, Rc::clone(&self.names)).returned_elements(node))
    }

    /// `_js_ts_fn_array_elem_class_type`: the class of the elements of what
    /// a function hands back, by its annotation, else by the array literal
    /// an arrow is.
    fn returned_elements(&self, function: Node<'t>) -> Name {
        let type_parameters = self.enclosing_type_parameters(function);
        if let Some(annotation) = function.child_by_field_name(sx::FIELD_RETURN_TYPE) {
            if self.names_shadowed_type(annotation, &type_parameters) {
                return UNKNOWN;
            }
            let written = self.typer.annotation_type(annotation);
            if let Some(element) = container_element(written.as_deref()) {
                return self.class_named(element, Some(&type_parameters), Some(function));
            }
        }
        // Python reads a block's returns here too, which name no array.
        if function.kind() != sx::ARROW_FUNCTION {
            return UNKNOWN;
        }
        let visible = self.names_visible_in(function);
        let body = function.child_by_field_name(sx::FIELD_BODY);
        self.array_class(body, |name| visible.contains(&name))
    }

    /// `_js_ts_annotation_has_shadowed_type`.
    fn names_shadowed_type(&self, annotation: Node<'t>, type_parameters: &NameSet) -> bool {
        let mut pending = vec![annotation];
        while let Some(node) = pending.pop() {
            if !kind_in(node, &[sx::NESTED_TYPE_IDENTIFIER, sx::TYPE_IDENTIFIER]) {
                pending.extend(named_children(node));
                continue;
            }
            let written = text(node, self.source());
            let root = written.split(DOT).next().unwrap_or_default();
            if !root.is_empty()
                && self.is_shadowed_type(root, Some(type_parameters), Some(annotation))
            {
                return true;
            }
        }
        false
    }

    /// `_js_ts_fn_visible_names`: what an arrow of no block and all around it
    /// bind.
    fn names_visible_in(&self, function: Node<'t>) -> NameSet {
        let mut names: NameSet = self.parameter_names(function).into_iter().collect();
        let mut current = self.parent(function);
        while let Some(here) = current {
            match here.kind() {
                sx::STATEMENT_BLOCK | sx::PROGRAM => {
                    names.extend(self.bound(here, false).iter());
                }
                sx::FOR_IN_STATEMENT | sx::FOR_STATEMENT => names.extend(self.loop_names(here)),
                sx::CATCH_CLAUSE => names.extend(self.caught(here)),
                _ if Kinds::JAVASCRIPT.is_function(here) => {
                    names.extend(self.parameter_names(here));
                }
                _ => {}
            }
            current = self.parent(here);
        }
        names
    }

    /// `_js_ts_resolve_visible_fn_decl`: the one function a call by name
    /// reaches, by the scopes around it.
    fn visible_function(
        &self,
        call: Node<'t>,
        name: Name,
        reading: &Reading<'_>,
    ) -> Option<Node<'t>> {
        let mut current = self.parent(call);
        while let Some(here) = current {
            let is_block = kind_in(here, &[sx::STATEMENT_BLOCK, sx::PROGRAM]);
            let bound = if is_block {
                self.block_function(here, name, call.start_byte())
            } else {
                self.scope_function(here, name)
            };
            match bound {
                Binding::Nothing => current = self.parent(here),
                Binding::Unreadable | Binding::Constant(..) => return None,
                Binding::Function(function) => {
                    let is_written = is_block
                        && (reading.reassigned.contains(&name)
                            || self.written_as_javascript(here).contains(&name));
                    return (!is_written).then_some(function);
                }
            }
        }
        None
    }

    /// `_js_ts_nonblock_binding`: what a loop, a catch, a function or a
    /// class binds the name to.
    fn scope_function(&self, scope: Node<'t>, name: Name) -> Binding<'t> {
        let unreadable = |names: Vec<Name>| {
            if names.contains(&name) {
                Binding::Unreadable
            } else {
                Binding::Nothing
            }
        };
        match scope.kind() {
            sx::FOR_IN_STATEMENT | sx::FOR_STATEMENT => unreadable(self.loop_names(scope)),
            sx::CATCH_CLAUSE => unreadable(self.caught(scope)),
            kind if Kinds::JAVASCRIPT.is_function(scope) => {
                if self.parameter_names(scope).contains(&name) {
                    Binding::Unreadable
                } else if SELF_NAMED.contains(&kind) && self.own_name(scope) == Some(name) {
                    Binding::Function(scope)
                } else {
                    Binding::Nothing
                }
            }
            kind if JAVASCRIPT_CLASSES.contains(&kind) => {
                unreadable(self.own_name(scope).into_iter().collect())
            }
            _ => Binding::Nothing,
        }
    }

    /// `_js_ts_block_visible_fn`: the one function a block binds the name
    /// to, a constant one only where it is already set.
    fn block_function(&self, block: Node<'t>, name: Name, call_start: usize) -> Binding<'t> {
        let bound = self.block_bindings(block).get(&name).copied();
        match bound.unwrap_or(Binding::Nothing) {
            Binding::Constant(function, set) if set <= call_start => Binding::Function(function),
            Binding::Constant(..) => Binding::Unreadable,
            bound => bound,
        }
    }

    /// What a block's statements bind each name to, read once for all the
    /// calls below the block.
    fn block_bindings(&self, block: Node<'t>) -> Rc<BlockBindings<'t>> {
        if let Some(known) = self.block_bindings.borrow().get(&block.id()) {
            return Rc::clone(known);
        }
        let mut found = BlockBindings::new();
        for statement in named_children(block).into_iter().filter_map(declaration_of) {
            for (name, binding) in self.statement_bindings(statement) {
                found
                    .entry(name)
                    .and_modify(|held| *held = Binding::Unreadable)
                    .or_insert(binding);
            }
        }
        let found = Rc::new(found);
        self.block_bindings
            .borrow_mut()
            .insert(block.id(), Rc::clone(&found));
        found
    }

    /// `_js_ts_stmt_visible_fn`, for every name the statement binds.
    fn statement_bindings(&self, statement: Node<'t>) -> BlockBindings<'t> {
        if kind_in(statement, &DECLARATIONS) {
            let mut found = self.constant_functions(statement);
            for name in self.declared(statement, false) {
                found.entry(name).or_insert(Binding::Unreadable);
            }
            return found;
        }
        let binding = if kind_in(statement, &HOISTED) {
            Binding::Function(statement)
        } else {
            Binding::Unreadable
        };
        let name = self.declared_name(statement, false);
        name.map(|name| (name, binding)).into_iter().collect()
    }

    /// `_js_ts_const_callable_init`: the function each `const` of a
    /// statement is.
    fn constant_functions(&self, statement: Node<'t>) -> BlockBindings<'t> {
        let mut found = BlockBindings::new();
        let is_const = statement.kind() == sx::LEXICAL_DECLARATION
            && statement
                .child(0)
                .is_some_and(|keyword| text(keyword, self.source()) == sx::CONST);
        if !is_const {
            return found;
        }
        for declarator in declarators(statement) {
            let Some(name) = self.own_name(declarator) else {
                continue;
            };
            let value = unparenthesized(declarator.child_by_field_name(sx::FIELD_VALUE));
            let binding = value
                .filter(|value| kind_in(*value, &FUNCTION_VALUES))
                .map_or(Binding::Unreadable, |function| {
                    Binding::Constant(function, statement.end_byte())
                });
            found.entry(name).or_insert(binding);
        }
        found
    }
}
