//! The class a method of a generic receiver hands back: `box.get()` of a
//! `Box<Widget>` is a `Widget` (`generic_receivers.py`). What the types say is
//! read by the rules of every language (`engine::generics`); here is what
//! JavaScript's and TypeScript's trees hold of them.

use std::collections::HashSet;
use std::sync::Arc;

use tree_sitter::Node;

use super::bindings::{
    caller_locals, type_parameters, typed_parameters, visible_type_parameters, written, Local,
    METHODS,
};
use super::nodes::DOT;
use super::receivers::Scene;
use super::resolver::{Resolver, Verdict, GUESSED};
use super::types::{member_of, Typer};
use super::view::remembered;
use crate::engine::generics::{
    all_applied, applied, written_value, Binding, Generics, Instance, Reader, Shape, Shapes,
};
use crate::engine::go::extract::named_children;
use crate::engine::js_ts::extract::kind_in;
use crate::engine::js_ts::syntax as sx;
use crate::engine::merge::Label;

const CLASSES: [&str; 2] = [sx::CLASS_DECLARATION, sx::ABSTRACT_CLASS_DECLARATION];
/// Where a method's result is written.
const RESULT_FIELDS: [&str; 2] = [sx::FIELD_RETURN_TYPE, sx::FIELD_TYPE];

/// A node's named children, the last first, each with the names around it.
fn below<'t>(node: Node<'t>, prefix: &str) -> Vec<(Node<'t>, String)> {
    let held = named_children(node).into_iter().rev();
    held.map(|child| (child, prefix.to_owned())).collect()
}

/// `_module_shapes`: a file's classes by their qualified names below its
/// module, but for those a function holds.
fn module_shapes(root: Node<'_>, source: &[u8]) -> Shapes {
    let mut shapes = Shapes::new();
    let mut waiting = below(root, "");
    while let Some((node, mut prefix)) = waiting.pop() {
        if kind_in(node, &METHODS) || node.kind() == sx::FUNCTION_DECLARATION {
            continue;
        }
        let is_class = kind_in(node, &CLASSES);
        if is_class || node.kind() == sx::INTERNAL_MODULE {
            let own = written(node.child_by_field_name(sx::FIELD_NAME), source);
            let name = format!("{prefix}{own}");
            prefix = format!("{name}{DOT}");
            if is_class {
                record_class(shapes.entry(name).or_default(), node, source);
            }
        }
        waiting.extend(below(node, &prefix));
    }
    shapes
}

fn record_class(shape: &mut Shape, class: Node<'_>, source: &[u8]) {
    let parameters = type_parameters(class, source);
    if !parameters.is_empty() {
        shape.parameters = parameters;
    }
    let headers = named_children(class)
        .into_iter()
        .filter(|child| child.kind() == sx::CLASS_HERITAGE);
    for base in headers.flat_map(|header| all_applied(&written(Some(header), source))) {
        shape.record_base(base);
    }
    if shape.parameters.is_empty() {
        return;
    }
    let body = class.child_by_field_name(sx::FIELD_BODY);
    let members = body.into_iter().flat_map(named_children);
    for method in members.filter(|member| kind_in(*member, &METHODS)) {
        let name = written(method.child_by_field_name(sx::FIELD_NAME), source);
        let own = type_parameters(method, source);
        shape.record_return(name, &written_result(method, source), &own);
    }
}

/// `_written_result`. A signature written as a statement of its own names its
/// result first in Dart, and every language is read by that rule.
fn written_result(method: Node<'_>, source: &[u8]) -> String {
    let first = named_children(method).into_iter().next();
    if let Some(first) = first.filter(|_| method.kind() == sx::FUNCTION_SIGNATURE) {
        return written(Some(first), source);
    }
    let result = RESULT_FIELDS
        .iter()
        .find_map(|field| method.child_by_field_name(field));
    written(result, source)
}

impl<'c, 't> Typer<'c, 't> {
    /// `caller_generics`.
    pub(super) fn generics(self, caller: Node<'t>) -> Generics {
        let mut found = Generics::default();
        let Some(body) = caller.child_by_field_name(sx::FIELD_BODY) else {
            return found;
        };
        let source = self.source();
        let hidden = visible_type_parameters(self.file, caller);
        for (name, annotation) in typed_parameters(caller, source) {
            if let Some(receiver) = self.instance(&annotation, &hidden) {
                found.bind_parameter(name, receiver, body.start_byte(), body.end_byte());
            }
        }
        // Most bodies apply no type, and need no walk.
        if found.is_empty() && !source[body.byte_range()].contains(&b'<') {
            return found;
        }
        for local in caller_locals(self.file, body) {
            let (receiver, result) = local
                .node
                .map(|node| self.local_value(node, &found, &hidden))
                .unwrap_or_default();
            let Local {
                name,
                start,
                end,
                sure,
                ..
            } = local;
            let binding = Binding {
                start,
                end,
                sure,
                receiver,
                result,
            };
            found.bind_local(name, binding);
        }
        found
    }

    /// What a write gives its name: an instance of the generic it is
    /// annotated with, or what a method of one hands back.
    fn local_value(
        self,
        local: Node<'t>,
        known: &Generics,
        hidden: &HashSet<String>,
    ) -> (Option<Instance>, Option<String>) {
        let source = self.source();
        let annotation = written(local.child_by_field_name(sx::FIELD_TYPE), source);
        let receiver = applied(&annotation).and_then(|_| self.instance(&annotation, hidden));
        let whole = written(Some(local), source);
        let result = known.result(written_value(&whole), local.start_byte());
        (receiver, result.map(str::to_owned))
    }
}

impl<'c, 't> Reader for Typer<'c, 't> {
    fn class(&self, name: &str) -> Option<String> {
        let is_class = |found: &String| self.view.label(found) == Some(Label::Class);
        Some(member_of(self.module_qn(), name))
            .filter(is_class)
            .or_else(|| {
                let found = self.type_named(name);
                found.or_else(|| Some(name.to_owned())).filter(is_class)
            })
    }

    fn shape(&self, owner: &str) -> Option<(Typer<'c, 't>, Arc<Shapes>, String)> {
        let module_qn = self.view.declaring_module(owner)?;
        let there = self.in_module(module_qn)?;
        let shapes = remembered(&self.view.shapes, module_qn.to_owned(), || {
            Some(Arc::new(module_shapes(there.file.root, there.source())))
        })?;
        let below = owner[module_qn.len() + DOT.len_utf8()..].to_owned();
        shapes
            .contains_key(&below)
            .then_some((there, shapes, below))
    }

    fn parents(&self, owner: &str) -> Vec<String> {
        self.view.parents(owner).to_vec()
    }
}

impl<'c, 't> Resolver<'c, 't> {
    /// `_generic_result_callee`: `b.get().render()` on a `Box<Widget>` calls
    /// `Widget.render`, whatever a guess says.
    pub(super) fn generic_callee(
        &self,
        scene: &Scene<'_, 't>,
        call: Node<'t>,
        name: &str,
        found: Option<String>,
    ) -> Option<String> {
        let Some((receiver, member)) = name.rsplit_once(DOT) else {
            return found;
        };
        if found.is_some() && !self.is_guessing() {
            return found;
        }
        let generics = scene
            .generics
            .get_or_init(|| self.typer.generics(scene.node));
        match generics.result(receiver, call.start_byte()) {
            Some(class) => self.exactly(class, member),
            None => found,
        }
    }

    /// `_exact_member`: the method a class known for certain declares.
    pub(super) fn exactly(&self, class: &str, member: &str) -> Option<String> {
        let found = member_of(class, member);
        let is_declared = self.view().label(&found) == Some(Label::Method);
        is_declared.then(|| {
            self.guess(Verdict::Exact);
            found
        })
    }

    /// Whether the last lookup's answer is a guess.
    pub(super) fn is_guessing(&self) -> bool {
        self.verdict.borrow().resolution() == GUESSED
    }
}
