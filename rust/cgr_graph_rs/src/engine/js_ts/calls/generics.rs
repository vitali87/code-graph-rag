//! The class a method of a generic receiver hands back: `box.get()` of a
//! `Box<Widget>` is a `Widget` (`generic_receivers.py`). A class's type
//! parameters are given their arguments at the receiver, never at its
//! declaration, and types are read as they are written.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use tree_sitter::Node;

use super::bindings::{
    all_applied, applied, caller_locals, is_name, is_word, type_parameters, type_text,
    typed_parameters, visible, visible_type_parameters, written, Applied, Local, Placed, METHODS,
};
use super::nodes::DOT;
use super::receivers::Scene;
use super::resolver::{Resolver, Verdict, GUESSED};
use super::types::{member_of, Typer};
use super::view::remembered;
use crate::engine::go::extract::named_children;
use crate::engine::ignore::python_str::{is_space, strip};
use crate::engine::js_ts::extract::kind_in;
use crate::engine::js_ts::syntax as sx;
use crate::engine::merge::registry::last_part;
use crate::engine::merge::Label;

const CLASSES: [&str; 2] = [sx::CLASS_DECLARATION, sx::ABSTRACT_CLASS_DECLARATION];
/// The bases that only name a class's type parameters. They are Python's,
/// read in every language.
const PROTOCOL: &str = "Protocol";
const GENERIC: &str = "Generic";
/// Where a method's result is written.
const RESULT_FIELDS: [&str; 2] = [sx::FIELD_RETURN_TYPE, sx::FIELD_TYPE];
const EQUALS: char = '=';
const SEMICOLON: char = ';';

/// What a class declares of its type parameters: the bases it applies to
/// types, and what each of its methods hands back.
#[derive(Debug, Default)]
pub(super) struct Shape {
    parameters: Vec<String>,
    is_protocol: bool,
    bases: Vec<Applied>,
    returns: HashMap<String, String>,
}

pub(super) type Shapes = HashMap<String, Shape>;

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
                shapes.entry(name).or_default().record_class(node, source);
            }
        }
        waiting.extend(below(node, &prefix));
    }
    shapes
}

impl Shape {
    fn record_class(&mut self, class: Node<'_>, source: &[u8]) {
        let parameters = type_parameters(class, source);
        if !parameters.is_empty() {
            self.parameters = parameters;
        }
        let headers = named_children(class)
            .into_iter()
            .filter(|child| child.kind() == sx::CLASS_HERITAGE);
        for base in headers.flat_map(|header| all_applied(&written(Some(header), source))) {
            match last_part(&base.name) {
                leaf @ (GENERIC | PROTOCOL) => {
                    self.is_protocol = leaf == PROTOCOL;
                    self.parameters = base.arguments;
                }
                _ => self.bases.push(base),
            }
        }
        if self.parameters.is_empty() {
            return;
        }
        let body = class.child_by_field_name(sx::FIELD_BODY);
        for member in body.into_iter().flat_map(named_children) {
            if kind_in(member, &METHODS) {
                self.record_return(member, source);
            }
        }
    }

    /// `_record_return`: overloads that hand back different types have no one
    /// answer.
    fn record_return(&mut self, method: Node<'_>, source: &[u8]) {
        let name = written(method.child_by_field_name(sx::FIELD_NAME), source);
        if name.is_empty() {
            return;
        }
        let result = written_result(method, source);
        let mut token = type_text(&result);
        if type_parameters(method, source)
            .iter()
            .any(|own| own == token)
        {
            token = "";
        }
        let known = self.returns.entry(name).or_insert_with(|| token.to_owned());
        if known != token {
            known.clear();
        }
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

/// The class each method of a receiver hands back, by its name; an empty
/// name where that is no class of the project.
type Results = HashMap<String, String>;

/// One value of a caller's name, from `start` to `end`, for certain up to
/// `sure`.
#[derive(Debug)]
struct Binding {
    start: usize,
    end: usize,
    sure: usize,
    receiver: Option<Results>,
    result: Option<String>,
}

impl Placed for Binding {
    fn holds_at(&self, at: usize) -> bool {
        self.start <= at && at < self.end
    }
}

/// `CallerGenerics`: the names of a caller that hold a generic's instance or
/// what a method of one hands back.
#[derive(Debug, Default)]
pub(super) struct Generics {
    bindings: HashMap<String, Vec<Binding>>,
}

impl Generics {
    fn visible(&self, name: &str, at: usize) -> Option<&Binding> {
        visible(self.bindings.get(name)?, at)
    }

    /// `result`: the class an expression at a byte is of; empty where it is
    /// known to be none of the project's.
    pub(super) fn result(&self, expression: &str, at: usize) -> Option<&str> {
        if let Some(bound) = self.visible(expression, at) {
            // Past the branch a write stands in, the name may hold either.
            return bound.result.as_deref().filter(|_| at < bound.sure);
        }
        let (name, method) = method_result(expression)?;
        let bound = self.visible(name, at).filter(|bound| at < bound.sure)?;
        bound.receiver.as_ref()?.get(method).map(String::as_str)
    }
}

/// `_RESULT`: the receiver and the method of `name.method(..)`, for a call
/// whose arguments hold no parentheses.
fn method_result(expression: &str) -> Option<(&str, &str)> {
    let word = |from: &'_ str| {
        from.find(|character| !is_word(character))
            .filter(|end| *end > 0)
    };
    let (name, rest) = expression.split_at(word(expression)?);
    let rest = rest.trim_start_matches(is_space).strip_prefix(DOT)?;
    let rest = rest.trim_start_matches(is_space);
    let (method, rest) = rest.split_at(word(rest)?);
    let arguments = rest
        .trim_start_matches(is_space)
        .strip_prefix('(')?
        .strip_suffix(')')?;
    (!arguments.contains(['(', ')'])).then_some((name, method))
}

/// `_written_value`: what stands after the first `=`.
fn written_value(local: Node<'_>, source: &[u8]) -> String {
    let whole = written(Some(local), source);
    let value = whole
        .split_once(EQUALS)
        .map_or("", |(_, value)| strip(value));
    strip(value.strip_suffix(SEMICOLON).unwrap_or(value)).to_owned()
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
        let end = body.end_byte();
        for (name, annotation) in typed_parameters(caller, source) {
            if let Some(receiver) = self.generic_receiver(&annotation, &hidden) {
                let binding = Binding {
                    start: body.start_byte(),
                    end,
                    sure: end,
                    receiver: Some(receiver),
                    result: None,
                };
                found.bindings.insert(name, vec![binding]);
            }
        }
        // Most bodies apply no type, and need no walk.
        if found.bindings.is_empty() && !source[body.byte_range()].contains(&b'<') {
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
            if receiver.is_some() || result.is_some() || found.bindings.contains_key(&name) {
                found.bindings.entry(name).or_default().push(Binding {
                    start,
                    end,
                    sure,
                    receiver,
                    result,
                });
            }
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
    ) -> (Option<Results>, Option<String>) {
        let source = self.source();
        let annotation = written(local.child_by_field_name(sx::FIELD_TYPE), source);
        let receiver =
            applied(&annotation).and_then(|_| self.generic_receiver(&annotation, hidden));
        let value = written_value(local, source);
        let result = known.result(&value, local.start_byte());
        (receiver, result.map(str::to_owned))
    }

    /// `GenericTypes.receiver`: what the methods of a type's instances hand
    /// back; for a class that is no generic itself, those of the one generic
    /// it extends.
    fn generic_receiver(self, spelling: &str, hidden: &HashSet<String>) -> Option<Results> {
        match applied(spelling) {
            Some(Applied { name, arguments }) => {
                let owner = self.generic_class(&name, hidden)?;
                let (_, shapes, below) = self.shape(&owner)?;
                self.specialized(shapes.get(&below)?, &arguments, hidden)
            }
            None if is_name(spelling) => self.of_only_base(&self.generic_class(spelling, hidden)?),
            None => None,
        }
    }

    /// `GenericTypes._class`: the class a name written in the file means.
    fn generic_class(self, name: &str, hidden: &HashSet<String>) -> Option<String> {
        if hidden.contains(name) {
            return None;
        }
        let is_class = |found: &String| self.view.label(found) == Some(Label::Class);
        Some(member_of(self.module_qn(), name))
            .filter(is_class)
            .or_else(|| {
                let found = self.type_named(name);
                found.or_else(|| Some(name.to_owned())).filter(is_class)
            })
    }

    /// `GenericTypes._shape`: the file that declares a class, read, its
    /// shapes and the class's name among them.
    fn shape(self, owner: &str) -> Option<(Typer<'c, 't>, Arc<Shapes>, String)> {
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

    /// `_only_base`: the methods of the one generic class `owner` extends,
    /// with the arguments its header gives it.
    fn of_only_base(self, owner: &str) -> Option<Results> {
        let parents = self.view.parents(owner);
        if parents.is_empty() {
            return None;
        }
        let (there, shapes, below) = self.shape(owner)?;
        let shape = shapes.get(&below)?;
        let [base] = shape.bases.as_slice() else {
            return None;
        };
        let hidden: HashSet<String> = shape.parameters.iter().cloned().collect();
        let parent = there
            .generic_class(&base.name, &hidden)
            .filter(|parent| parents.contains(parent))?;
        let (_, above, name) = there.shape(&parent)?;
        there.specialized(above.get(&name)?, &base.arguments, &hidden)
    }

    /// `_specialized`: what the methods hand back once the class's type
    /// parameters are `arguments`, read in this file.
    fn specialized(
        self,
        shape: &Shape,
        arguments: &[String],
        hidden: &HashSet<String>,
    ) -> Option<Results> {
        if shape.parameters.is_empty() || shape.parameters.len() != arguments.len() {
            return None;
        }
        let values: HashMap<&str, String> = shape
            .parameters
            .iter()
            .zip(arguments)
            .map(|(parameter, argument)| {
                let class = self.generic_class(argument, hidden).unwrap_or_default();
                (parameter.as_str(), class)
            })
            .collect();
        if shape.is_protocol && values.values().all(String::is_empty) {
            return None;
        }
        let results = shape.returns.iter().filter_map(|(method, result)| {
            Some((method.clone(), values.get(result.as_str())?.clone()))
        });
        Some(results.collect())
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
