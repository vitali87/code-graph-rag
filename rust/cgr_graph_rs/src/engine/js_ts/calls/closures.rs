//! The types a nested JS/TS function reads from the functions around it
//! (`_captured_variable_types` in `codebase_rag/parsers/type_inference.py`,
//! `own_scope_variable_types` of `JsTypeInferenceEngine`, issue #3200):
//! `r = new Range()` in `outer` types `r.reset()` in a function inside
//! `outer` too, unless that function or one between them binds `r` itself.

use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use tree_sitter::Node;

use super::file::File;
use super::locals::path_root;
use super::nodes::{
    field_name, inner_children, name_of, pattern_names, CALLABLES, CLASSES, SELF_NAMED,
};
use super::scopes::{declarator_span, holds_at, names_itself, parameter_names, span_of, Span};
use super::types::{Typer, Types};
use crate::engine::js_ts::extract::{kind_in, same};
use crate::engine::js_ts::syntax as sx;

/// A function's own variables by the span each holds in; one mapped to None
/// is declared there without a type, and still hides a name further out.
pub type OwnScopes = HashMap<Span, HashMap<String, Option<String>>>;

/// What each typed variable falls back to once a write disagrees: its
/// annotation, if any.
type Annotated = HashMap<(Span, String), Option<String>>;

/// A plain write to a variable: its name, where it is written and the type
/// of the value.
struct Write {
    name: String,
    at: usize,
    value_type: Option<String>,
}

/// What a scope is to the functions nested at one place in it: the types of
/// its variables there, and every name it hides from further out.
#[derive(Default)]
pub struct Layer {
    types: Vec<(String, String)>,
    hides: HashSet<String>,
}

/// The layers of a file, by scope and the spans around the place.
pub type Layers = HashMap<(usize, Vec<Span>), Rc<Layer>>;

/// A nested scope and the one around it, by its place in the walk's list.
struct Nested<'t> {
    scope: Node<'t>,
    around: Option<usize>,
}

/// What `_scan_own_scope_body` finds in a function's own body: the plain
/// writes with the name each writes, and the scopes nested in it.
#[derive(Default)]
struct OwnBody<'t> {
    writes: Vec<(String, Node<'t>)>,
    nested: Vec<Node<'t>>,
}

/// Whether a node is a scope of its own: a function, or a class's `static`
/// block.
fn is_own_scope(node: Node<'_>) -> bool {
    kind_in(node, &CALLABLES) || node.kind() == sx::CLASS_STATIC_BLOCK
}

/// `_js_plain_write_target`: the plain name an assignment writes.
fn write_target(node: Node<'_>, source: &[u8]) -> Option<String> {
    if !kind_in(
        node,
        &[
            sx::ASSIGNMENT_EXPRESSION,
            sx::AUGMENTED_ASSIGNMENT_EXPRESSION,
        ],
    ) {
        return None;
    }
    let left = node
        .child_by_field_name(sx::FIELD_LEFT)
        .filter(|left| left.kind() == sx::IDENTIFIER)?;
    name_of(left, source)
}

impl<'t> Typer<'_, 't> {
    /// `own_scope_variable_types`: the variables a function declares itself,
    /// by where each holds. A variable keeps its type only while every plain
    /// write to it agrees, one in a nested function included: the function
    /// that captures it may run after the write.
    pub fn own_scopes(self, function: Node<'t>) -> Rc<OwnScopes> {
        if let Some(found) = self.file.own_scopes.borrow().get(&function.id()) {
            return Rc::clone(found);
        }
        let scopes = Rc::new(self.read_own_scopes(function));
        self.file
            .own_scopes
            .borrow_mut()
            .insert(function.id(), Rc::clone(&scopes));
        scopes
    }

    fn read_own_scopes(self, function: Node<'t>) -> OwnScopes {
        let mut scopes = OwnScopes::new();
        for (name, spans) in self.file.bindings_of(function).iter() {
            for held in spans {
                scopes
                    .entry((held.start, held.end))
                    .or_default()
                    .insert(name.clone(), None);
            }
        }
        let mut annotated = Annotated::new();
        let parameters = self.parameter_types(function);
        if !parameters.is_empty() {
            let whole = span_of(function);
            let held = scopes.entry(whole).or_default();
            for (name, found) in parameters {
                annotated.insert((whole, name.clone()), Some(found.clone()));
                held.insert(name, Some(found));
            }
        }
        let writes = self.own_writes(function, &mut scopes, &mut annotated);
        apply_writes(&mut scopes, &annotated, writes);
        scopes
    }

    /// `_walk_own_scope`: the function's typed declarators recorded, and the
    /// plain writes to the names it holds a type for. Its nested functions
    /// are walked only when it holds one.
    fn own_writes(
        self,
        function: Node<'t>,
        scopes: &mut OwnScopes,
        annotated: &mut Annotated,
    ) -> Vec<Write> {
        let body = if same(function, self.file.root) {
            Some(function)
        } else {
            function.child_by_field_name(sx::FIELD_BODY)
        };
        let Some(body) = body else {
            return Vec::new();
        };
        let found = self.scan_own_body(body, function, scopes, annotated);
        let typed: HashSet<String> = scopes
            .values()
            .flatten()
            .filter(|(_, found)| found.is_some())
            .map(|(name, _)| name.clone())
            .collect();
        if typed.is_empty() {
            return Vec::new();
        }
        let mut writes: Vec<Write> = found
            .writes
            .into_iter()
            .filter(|(name, _)| typed.contains(name))
            .map(|(name, node)| self.write_of(name, node))
            .collect();
        self.nested_writes(&found.nested, &typed, &mut writes);
        writes
    }

    fn scan_own_body(
        self,
        body: Node<'t>,
        function: Node<'t>,
        scopes: &mut OwnScopes,
        annotated: &mut Annotated,
    ) -> OwnBody<'t> {
        let mut found = OwnBody::default();
        let mut pending = inner_children(body);
        pending.reverse();
        while let Some(node) = pending.pop() {
            if is_own_scope(node) {
                found.nested.push(node);
                continue;
            }
            if node.kind() == sx::VARIABLE_DECLARATOR {
                self.record_own_declarator(node, function, scopes, annotated);
            } else if let Some(name) = write_target(node, self.source()) {
                found.writes.push((name, node));
            }
            let mut inner = inner_children(node);
            inner.reverse();
            pending.extend(inner);
        }
        found
    }

    /// `_collect_nested_scope_writes`: the writes in nested functions to
    /// names none of them binds where the write is.
    fn nested_writes(self, nested: &[Node<'t>], typed: &HashSet<String>, writes: &mut Vec<Write>) {
        let mut scopes: Vec<Nested<'t>> = Vec::new();
        let mut pending: Vec<(Node<'t>, usize)> = Vec::new();
        for scope in nested.iter().rev() {
            let at = scopes.len();
            scopes.push(Nested {
                scope: *scope,
                around: None,
            });
            pending.extend(
                inner_children(*scope)
                    .into_iter()
                    .rev()
                    .map(|node| (node, at)),
            );
        }
        while let Some((node, mut around)) = pending.pop() {
            if is_own_scope(node) {
                scopes.push(Nested {
                    scope: node,
                    around: Some(around),
                });
                around = scopes.len() - 1;
            } else if let Some(name) =
                write_target(node, self.source()).filter(|name| typed.contains(name))
            {
                if !self.is_bound_within(&scopes, around, &name, node.start_byte()) {
                    writes.push(self.write_of(name, node));
                }
            }
            let inner = inner_children(node);
            pending.extend(inner.into_iter().rev().map(|node| (node, around)));
        }
    }

    /// `_js_written_in_own_scope`: whether a nested function around a write
    /// binds the name where it is written.
    fn is_bound_within(
        self,
        scopes: &[Nested<'t>],
        innermost: usize,
        name: &str,
        at: usize,
    ) -> bool {
        let mut current = Some(innermost);
        while let Some(here) = current.map(|here| &scopes[here]) {
            if names_itself(here.scope, name, self.source())
                || holds_at(&self.file.bindings_of(here.scope), name, at, None)
            {
                return true;
            }
            current = here.around;
        }
        false
    }

    fn write_of(self, name: String, node: Node<'t>) -> Write {
        Write {
            name,
            at: node.start_byte(),
            value_type: node
                .child_by_field_name(sx::FIELD_RIGHT)
                .and_then(|value| self.value_type(value)),
        }
    }

    /// `_record_own_declarator`.
    fn record_own_declarator(
        self,
        declarator: Node<'t>,
        function: Node<'t>,
        scopes: &mut OwnScopes,
        annotated: &mut Annotated,
    ) {
        let mut typed = Types::new();
        if same(function, self.file.root) {
            let name = field_name(declarator, sx::FIELD_NAME, self.source());
            if let (Some(name), Some(found)) = (name, self.module_declarator_type(declarator)) {
                typed.insert(name, found);
            }
        } else {
            self.record_declarator(declarator, &mut typed);
        }
        if typed.is_empty() {
            return;
        }
        let span = declarator_span(self.file, declarator, function);
        let annotation = declarator
            .child_by_field_name(sx::FIELD_TYPE)
            .and_then(|annotation| self.annotation_type(annotation));
        let held = scopes.entry(span).or_default();
        for (name, found) in typed {
            annotated.insert((span, name.clone()), annotation.clone());
            held.insert(name, Some(found));
        }
    }

    /// `_module_declarator_type`: the type of a variable of the module
    /// itself. An object literal's own `run` is found by the variable's
    /// name.
    fn module_declarator_type(self, declarator: Node<'t>) -> Option<String> {
        declarator
            .child_by_field_name(sx::FIELD_NAME)
            .filter(|target| target.kind() == sx::IDENTIFIER)?;
        let value = declarator.child_by_field_name(sx::FIELD_VALUE);
        if value.is_some_and(|value| value.kind() == sx::OBJECT) {
            return None;
        }
        if let Some(annotation) = declarator.child_by_field_name(sx::FIELD_TYPE) {
            return self.annotation_type(annotation);
        }
        let value = value?;
        if value.kind() == sx::CALL_EXPRESSION {
            return self.call_type(value);
        }
        self.value_type(value)
    }

    /// `_captured_variable_types`: the variables a nested function reads
    /// from the functions around it, the nearest binding deciding.
    pub fn captured_types(self, caller: Node<'t>) -> Types {
        let mut captured = Types::new();
        let Some(mut scope) = self.enclosing_function(caller) else {
            return captured;
        };
        let at = caller.start_byte();
        let mut hidden: HashSet<String> = own_names(self.file, caller).iter().cloned().collect();
        hidden.extend(self.class_names_between(caller, Some(scope)));
        let mut nearer: Vec<Rc<Layer>> = Vec::new();
        loop {
            let layer = self.layer(scope, at);
            for (name, found) in &layer.types {
                let base = path_root(name);
                if !hidden.contains(base) && !nearer.iter().any(|near| near.hides.contains(base)) {
                    captured
                        .entry(name.clone())
                        .or_insert_with(|| found.clone());
                }
            }
            let Some(outer) = self.enclosing_function(scope) else {
                return captured;
            };
            hidden.extend(self.class_names_between(scope, Some(outer)));
            nearer.push(layer);
            scope = outer;
        }
    }

    /// What a scope is to a function at a place in it, worked out once for
    /// all the functions in the same blocks.
    fn layer(self, scope: Node<'t>, at: usize) -> Rc<Layer> {
        let bindings = self.own_scopes(scope);
        let mut around: Vec<Span> = bindings
            .keys()
            .filter(|(start, end)| *start <= at && at < *end)
            .copied()
            .collect();
        around.sort_by_key(|(start, end)| (Reverse(*start), *end));
        let key = (scope.id(), around);
        if let Some(found) = self.file.layers.borrow().get(&key) {
            return Rc::clone(found);
        }
        let mut layer = Layer::default();
        for span in &key.1 {
            let held = &bindings[span];
            let typed = held
                .iter()
                .filter(|(name, _)| !layer.hides.contains(path_root(name)))
                .filter_map(|(name, found)| Some((name.clone(), found.clone()?)));
            layer.types.extend(typed);
            layer.hides.extend(held.keys().cloned());
        }
        let own = self.names_hidden_by(scope, &bindings, &key.1);
        layer.hides.extend(own);
        let layer = Rc::new(layer);
        self.file.layers.borrow_mut().insert(key, Rc::clone(&layer));
        layer
    }

    /// `_enclosing_function`: the function whose locals a node closes over.
    fn enclosing_function(self, node: Node<'t>) -> Option<Node<'t>> {
        self.returns_from(node)
    }

    /// `_names_scope_hides`: the names a function binds itself, but for one
    /// declared only in blocks the caller is not in, which hides nothing
    /// from it unless the function also assigns the name.
    fn names_hidden_by(
        self,
        scope: Node<'t>,
        bindings: &OwnScopes,
        around: &[Span],
    ) -> Vec<String> {
        let held: HashSet<&String> = around
            .iter()
            .flat_map(|span| bindings[span].keys())
            .collect();
        let outside: HashSet<&String> = bindings
            .iter()
            .filter(|(span, _)| !around.contains(span))
            .flat_map(|(_, names)| names.keys())
            .filter(|name| !held.contains(name))
            .collect();
        let own = own_names(self.file, scope);
        let assigned = assigned_names(self.file, scope);
        own.iter()
            .filter(|name| !outside.contains(name) || assigned.contains(*name))
            .cloned()
            .collect()
    }

    /// `_js_ts_class_names_between`: the names the classes around a node
    /// below `stop` bind there, and those their `static` blocks declare.
    fn class_names_between(self, node: Node<'t>, stop: Option<Node<'t>>) -> Vec<String> {
        let mut names = Vec::new();
        let mut current = self.file.parent(node);
        while let Some(here) = current.filter(|here| !stop.is_some_and(|stop| same(stop, *here))) {
            if here.kind() == sx::CLASS_STATIC_BLOCK {
                names.extend(own_names(self.file, here).iter().cloned());
            } else if kind_in(here, &CLASSES) {
                names.extend(field_name(here, sx::FIELD_NAME, self.source()));
            }
            current = self.file.parent(here);
        }
        names
    }
}

/// `_apply_own_scope_writes`: a variable written with another type than it
/// holds is left its annotation.
fn apply_writes(scopes: &mut OwnScopes, annotated: &Annotated, writes: Vec<Write>) {
    for write in writes {
        let innermost = scopes
            .iter()
            .filter(|(span, names)| {
                names.contains_key(&write.name) && span.0 <= write.at && write.at < span.1
            })
            .map(|(span, _)| *span)
            .min_by_key(|(start, end)| (Reverse(*start), *end));
        let Some(span) = innermost else {
            continue;
        };
        let Some(held) = scopes
            .get_mut(&span)
            .and_then(|names| names.get_mut(&write.name))
        else {
            continue;
        };
        if held.is_some() && write.value_type != *held {
            *held = annotated.get(&(span, write.name)).cloned().flatten();
        }
    }
}

/// `js_ts_own_scope_names`: every name a function binds itself rather than
/// reads from around it, a plain name it assigns among them.
pub fn own_names<'t>(file: &File<'t>, function: Node<'t>) -> Rc<HashSet<String>> {
    if let Some(found) = file.own_names.borrow().get(&function.id()) {
        return Rc::clone(found);
    }
    let source = file.source;
    let mut names: HashSet<String> = HashSet::new();
    if function.kind() != sx::CLASS && kind_in(function, &SELF_NAMED) {
        names.extend(field_name(function, sx::FIELD_NAME, source));
    }
    names.extend(parameter_names(function, source));
    each_own_node(function, |node| names.extend(names_bound_by(node, source)));
    let names = Rc::new(names);
    file.own_names
        .borrow_mut()
        .insert(function.id(), Rc::clone(&names));
    names
}

/// `js_ts_assigned_names`: every plain name a function assigns itself.
fn assigned_names<'t>(file: &File<'t>, function: Node<'t>) -> Rc<HashSet<String>> {
    if let Some(found) = file.assigned_names.borrow().get(&function.id()) {
        return Rc::clone(found);
    }
    let mut names = HashSet::new();
    each_own_node(function, |node| {
        if node.kind() == sx::ASSIGNMENT_EXPRESSION {
            names.extend(write_target(node, file.source));
        }
    });
    let names = Rc::new(names);
    file.assigned_names
        .borrow_mut()
        .insert(function.id(), Rc::clone(&names));
    names
}

/// Each node of a function's body with named children, those of the
/// functions in it left out, themselves read.
fn each_own_node<'t>(function: Node<'t>, mut read: impl FnMut(Node<'t>)) {
    let mut pending = function
        .child_by_field_name(sx::FIELD_BODY)
        .map(inner_children)
        .unwrap_or_default();
    while let Some(node) = pending.pop() {
        read(node);
        if !kind_in(node, &CALLABLES) {
            pending.extend(inner_children(node));
        }
    }
}

/// `_js_ts_names_bound_by`: the names one node binds in the scope it is in.
fn names_bound_by(node: Node<'_>, source: &[u8]) -> Vec<String> {
    let bound = |field: &str| -> Vec<String> {
        node.child_by_field_name(field)
            .map(|target| pattern_names(target, source).into_iter().collect())
            .unwrap_or_default()
    };
    match node.kind() {
        sx::FUNCTION_DECLARATION | sx::GENERATOR_FUNCTION_DECLARATION | sx::CLASS_DECLARATION => {
            field_name(node, sx::FIELD_NAME, source)
                .into_iter()
                .collect()
        }
        sx::VARIABLE_DECLARATOR => bound(sx::FIELD_NAME),
        sx::FOR_IN_STATEMENT => bound(sx::FIELD_LEFT),
        sx::CATCH_CLAUSE => bound(sx::FIELD_PARAMETER),
        sx::ASSIGNMENT_EXPRESSION => write_target(node, source).into_iter().collect(),
        _ => Vec::new(),
    }
}
