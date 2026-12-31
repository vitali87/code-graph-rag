//! What each function introduces under a name, where it holds and what it
//! gives the name (`_js_scope_introductions` in `call_processor.py`):
//!
//! * for the caller of a call and each function around it
//!   (`_js_enclosing_introductions`): `api.run()` on a parameter or a local
//!   `api` is that value's, never the object literal the module or an import
//!   binds to the name;
//! * for a name where it is read (`_js_innermost_introduction`).

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use tree_sitter::Node;

use super::file::File;
use super::nodes::{field_name, inner_children, pattern_names, CALLABLES, FUNCTION_VALUES};
use super::scopes::{declarator_span, loop_span, names_itself, parameter_names, span_of, Span};
use crate::engine::go::extract::named_children;
use crate::engine::js_ts::extract::{kind_in, object_literal_binding, FileWrites, OBJECT_WRAPPERS};
use crate::engine::js_ts::syntax as sx;

/// What an introduction gives its name (the kinds `_JS_DECL_PARAM` and its
/// like, with their value).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Given<'t> {
    /// What the callable is called with.
    Argument(Node<'t>),
    /// The value it is declared with.
    Value(Node<'t>),
    /// A part of the value it is destructured from.
    Part(Node<'t>),
    /// What the text does not tell.
    Unknown,
}

/// One introduction of a name by a function, a static block or the module
/// (`_JsIntroduction`): the bytes it governs and what it gives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Introduced<'t> {
    pub span: Span,
    pub given: Given<'t>,
}

impl Introduced<'_> {
    pub fn covers(&self, at: usize) -> bool {
        self.span.0 <= at && at < self.span.1
    }
}

/// What a scope itself introduces, by name.
pub type OwnNames<'t> = HashMap<String, Vec<Introduced<'t>>>;

/// `_js_scope_introductions`: what the scope itself binds, a nested callable
/// keeping its own; read once for each scope.
pub fn introduced_by<'t>(file: &File<'t>, scope: Node<'t>) -> Rc<OwnNames<'t>> {
    if let Some(names) = file.introduced.borrow().get(&scope.id()) {
        return Rc::clone(names);
    }
    let names = Rc::new(read_scope(file, scope));
    file.introduced
        .borrow_mut()
        .insert(scope.id(), Rc::clone(&names));
    names
}

fn read_scope<'t>(file: &File<'t>, scope: Node<'t>) -> OwnNames<'t> {
    let mut names = OwnNames::new();
    let mut hold = |name: String, span, given| {
        if !name.is_empty() {
            names
                .entry(name)
                .or_default()
                .push(Introduced { span, given });
        }
    };
    if kind_in(scope, &CALLABLES) {
        for name in parameter_names(scope, file.source) {
            hold(name, span_of(scope), Given::Argument(scope));
        }
    }
    let mut pending = inner_children(scope);
    while let Some(node) = pending.pop() {
        if is_scope(node) {
            continue;
        }
        if let Some((target, span, given)) = introduced_at(file, node, scope) {
            for name in pattern_names(target, file.source) {
                hold(name, span, given);
            }
        }
        pending.extend(inner_children(node));
    }
    names
}

/// What a declarator, a loop or a `catch` binds: the target, where it holds
/// and what it is given.
fn introduced_at<'t>(
    file: &File<'t>,
    node: Node<'t>,
    scope: Node<'t>,
) -> Option<(Node<'t>, Span, Given<'t>)> {
    match node.kind() {
        sx::VARIABLE_DECLARATOR => {
            let target = node.child_by_field_name(sx::FIELD_NAME)?;
            let given = match node.child_by_field_name(sx::FIELD_VALUE) {
                Some(value) if target.kind() == sx::IDENTIFIER => Given::Value(value),
                Some(value) => Given::Part(value),
                None => Given::Unknown,
            };
            Some((target, declarator_span(file, node, scope), given))
        }
        sx::FOR_IN_STATEMENT => Some((
            node.child_by_field_name(sx::FIELD_LEFT)?,
            loop_span(node, scope)?,
            Given::Unknown,
        )),
        sx::CATCH_CLAUSE => Some((
            node.child_by_field_name(sx::FIELD_PARAMETER)?,
            span_of(node),
            Given::Unknown,
        )),
        _ => None,
    }
}

/// `_js_innermost_introduction`: what the name read at `site` is given, and
/// the scope that introduces it. The first scope out whose introductions
/// hold there decides, for nothing when its innermost ones tie.
pub fn introduction_at<'t>(
    file: &File<'t>,
    site: Node<'t>,
    name: &str,
) -> Option<(Node<'t>, Given<'t>)> {
    let at = site.start_byte();
    let mut current = file.parent(site);
    while let Some(scope) = current {
        let outer = file.parent(scope);
        if is_scope(scope) || outer.is_none() {
            let names = introduced_by(file, scope);
            let mut holding: Vec<Introduced<'t>> = names
                .get(name)
                .into_iter()
                .flatten()
                .filter(|found| found.covers(at))
                .copied()
                .collect();
            if let Some(start) = holding.iter().map(|found| found.span.0).max() {
                holding.retain(|found| found.span.0 == start);
                return match holding.as_slice() {
                    [only] => Some((scope, only.given)),
                    _ => None,
                };
            }
        }
        if names_itself(scope, name, file.source) {
            return Some((scope, Given::Unknown));
        }
        current = outer;
    }
    None
}

/// One introduction of a name by a function (`JsLocalIntro`): the bytes it
/// governs, whether the name binds an object literal there whose members are
/// reached through it, and where the function owning it starts, whose
/// literals share one binding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Introduction {
    pub start: usize,
    pub end: usize,
    pub is_literal: bool,
    pub owner: usize,
}

impl Introduction {
    fn new((start, end): Span, owner: Node<'_>) -> Introduction {
        Introduction {
            start,
            end,
            is_literal: false,
            owner: owner.start_byte(),
        }
    }

    pub fn covers(&self, at: usize) -> bool {
        self.start <= at && at < self.end
    }
}

type ByName = HashMap<String, Vec<Introduction>>;

/// What the scopes of one file introduce, each scope read once.
pub struct Introductions<'c, 't> {
    file: &'c File<'t>,
    writes: RefCell<FileWrites<'t>>,
    own: RefCell<HashMap<usize, Rc<ByName>>>,
    declared: RefCell<HashMap<usize, Rc<ByName>>>,
    inside: RefCell<HashMap<usize, Rc<ByName>>>,
    parameters: RefCell<HashMap<usize, Rc<HashSet<String>>>>,
}

/// Whether the node is a function or a static block, with locals of its own
/// (`_JS_BINDING_SCOPES`).
fn is_scope(node: Node<'_>) -> bool {
    kind_in(node, &CALLABLES) || node.kind() == sx::CLASS_STATIC_BLOCK
}

fn read<'t>(
    known: &RefCell<HashMap<usize, Rc<ByName>>>,
    scope: Node<'t>,
    find: impl FnOnce() -> ByName,
) -> Rc<ByName> {
    if let Some(names) = known.borrow().get(&scope.id()) {
        return Rc::clone(names);
    }
    let names = Rc::new(find());
    known.borrow_mut().insert(scope.id(), Rc::clone(&names));
    names
}

fn add(names: &mut ByName, name: String, introduction: Introduction) {
    if !name.is_empty() {
        names.entry(name).or_default().push(introduction);
    }
}

impl<'c, 't> Introductions<'c, 't> {
    pub fn new(file: &'c File<'t>) -> Introductions<'c, 't> {
        Introductions {
            file,
            writes: RefCell::new(FileWrites::new(file.root)),
            own: RefCell::default(),
            declared: RefCell::default(),
            inside: RefCell::default(),
            parameters: RefCell::default(),
        }
    }

    /// `_js_receiver_is_shadowed`: whether a binding below the module holds
    /// the name at the byte.
    pub fn is_shadowed_at(&self, at: usize, name: &str) -> bool {
        self.writes
            .borrow_mut()
            .is_shadowed_at(at, name, self.file.source)
    }

    /// Whether the name is a parameter of `caller` or of a function around
    /// it (`_record_js_parameter_names`).
    pub fn is_parameter(&self, caller: Node<'t>, name: &str) -> bool {
        let mut current = Some(caller);
        while let Some(scope) = current {
            if kind_in(scope, &CALLABLES) && self.parameters_of(scope).contains(name) {
                return true;
            }
            current = self.file.parent(scope);
        }
        false
    }

    fn parameters_of(&self, callable: Node<'t>) -> Rc<HashSet<String>> {
        let known = self.parameters.borrow().get(&callable.id()).cloned();
        known.unwrap_or_else(|| {
            let names = parameter_names(callable, self.file.source);
            let names = Rc::new(names.into_iter().collect());
            self.parameters
                .borrow_mut()
                .insert(callable.id(), Rc::clone(&names));
            names
        })
    }

    /// Every introduction of the name by `caller` or a function around it,
    /// the caller's own first.
    pub fn of(&self, caller: Node<'t>, name: &str) -> Vec<Introduction> {
        let mut found = Vec::new();
        let mut take = |names: &ByName| {
            found.extend(names.get(name).into_iter().flatten().copied());
        };
        let mut current = Some(caller);
        while let Some(scope) = current {
            if is_scope(scope) {
                take(&read(&self.own, scope, || self.own_names(scope)));
                if scope.id() == caller.id() {
                    take(&read(&self.inside, scope, || self.names_inside(scope)));
                } else {
                    take(&read(&self.declared, scope, || self.declared_names(scope)));
                }
            }
            current = self.file.parent(scope);
        }
        found
    }

    /// What the scope itself binds.
    fn own_names(&self, scope: Node<'t>) -> ByName {
        let mut names = ByName::new();
        for (name, own) in introduced_by(self.file, scope).iter() {
            for introduced in own {
                let is_literal = match introduced.given {
                    Given::Value(value) => self.binds_literal(value),
                    _ => false,
                };
                let introduction = Introduction {
                    is_literal,
                    ..Introduction::new(introduced.span, scope)
                };
                add(&mut names, name.clone(), introduction);
            }
        }
        names
    }

    /// `binds_object_literal`: whether the value is an object literal some
    /// member of which is reached through the name it is bound to.
    fn binds_literal(&self, value: Node<'t>) -> bool {
        let mut value = Some(value);
        while let Some(here) = value.filter(|here| kind_in(*here, &OBJECT_WRAPPERS)) {
            value = here.named_child(0);
        }
        let Some(literal) = value.filter(|value| value.kind() == sx::OBJECT) else {
            return false;
        };
        named_children(literal)
            .into_iter()
            .filter_map(|member| {
                if member.kind() == sx::PAIR {
                    member.child_by_field_name(sx::FIELD_VALUE)
                } else {
                    Some(member)
                }
            })
            .filter(|function| {
                function.kind() == sx::METHOD_DEFINITION || kind_in(*function, &FUNCTION_VALUES)
            })
            .any(|function| {
                let mut writes = self.writes.borrow_mut();
                object_literal_binding(function, self.file.source, &mut writes).is_some()
            })
    }

    /// The functions declared under the scope, outside any other callable:
    /// each hides the module's name in the block that holds it.
    fn declared_names(&self, scope: Node<'t>) -> ByName {
        let mut names = ByName::new();
        let mut pending = inner_children(scope);
        while let Some(node) = pending.pop() {
            if kind_in(node, &CALLABLES) {
                self.note_declared(node, scope, &mut names);
            } else {
                pending.extend(inner_children(node));
            }
        }
        names
    }

    fn note_declared(&self, node: Node<'t>, scope: Node<'t>, names: &mut ByName) {
        let holder = node
            .parent()
            .filter(|_| node.kind() == sx::FUNCTION_DECLARATION);
        let name = field_name(node, sx::FIELD_NAME, self.file.source);
        if let (Some(holder), Some(name)) = (holder, name) {
            add(names, name, Introduction::new(span_of(holder), scope));
        }
    }

    /// What every callable nested in the caller introduces: an inline
    /// callback's parameter shadows the name in that callback, and a local
    /// of its own does too, neither an object literal this caller reads.
    fn names_inside(&self, caller: Node<'t>) -> ByName {
        let mut names = ByName::new();
        let mut pending = inner_children(caller);
        while let Some(node) = pending.pop() {
            if kind_in(node, &CALLABLES) {
                self.note_declared(node, caller, &mut names);
                for (name, own) in read(&self.own, node, || self.own_names(node)).iter() {
                    for introduction in own {
                        let plain = Introduction {
                            is_literal: false,
                            ..*introduction
                        };
                        add(&mut names, name.clone(), plain);
                    }
                }
            }
            pending.extend(inner_children(node));
        }
        names
    }
}
