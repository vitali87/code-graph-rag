//! The name a method reaches its class's instance by, where something else
//! has taken that name, and what the methods write on it
//! (`codebase_rag/parsers/py/receiver_rebinding.py`).

use std::collections::HashSet;

use crate::engine::py::syntax as py;
use crate::engine::py::types::lookups::target_binds;
use crate::engine::py::types::receivers::is_static_method;
use crate::engine::py::types::scopes::{parameter_names, COMPREHENSIONS, LEFT_BINDERS};
use crate::engine::py::types::syntax_node::Syn;
use crate::engine::py::types::walks::{walrus_parts, walruses_under};

/// From a byte of the source to another.
pub type Span = (usize, usize);

/// What a target gone into for the attributes it writes is
/// (`PY_ATTRIBUTE_TARGET_CONTAINERS`).
const CONTAINERS: [&str; 5] = [
    py::PATTERN_LIST,
    py::TUPLE_PATTERN,
    py::LIST_PATTERN,
    py::LIST_SPLAT_PATTERN,
    py::PARENTHESIZED_EXPRESSION,
];

fn takes(scope: Syn<'_>, name: &str) -> bool {
    parameter_names(scope).iter().any(|held| held == name)
}

/// `_is_method`: whether a def stands right in a class's body.
fn is_method(function: Syn<'_>) -> bool {
    let parent = function.parent();
    let decorated = parent.filter(|parent| parent.is(py::DECORATED_DEFINITION));
    let block = decorated.map_or(parent, Syn::parent);
    let block = block.filter(|block| block.is(py::BLOCK));
    let class = block.and_then(Syn::parent);
    class.is_some_and(|class| class.is(py::CLASS_DEFINITION))
}

/// `_receiver_parameter`: a method's first parameter, unless it is static.
fn receiver_parameter(method: Syn<'_>) -> Option<String> {
    if is_static_method(method) {
        return None;
    }
    parameter_names(method).into_iter().next()
}

/// `_rewrites_own`: whether a method, or a def in it that says `nonlocal`,
/// binds its local `name` again.
fn rewrites_own(method: Syn<'_>, name: &str) -> bool {
    if method.facts().binds(name) {
        return true;
    }
    let mut pending = method.named();
    while let Some(node) = pending.pop() {
        if node.is(py::FUNCTION_DEFINITION) && node.facts().is_nonlocal(name) {
            return true;
        }
        pending.extend(node.named());
    }
    false
}

/// `bound_receiver`: the name `caller` reaches its class's instance by, or the
/// class in a class method: the first parameter of the method around it,
/// unless a def or a lambda in between has the name for something else.
pub fn bound_receiver<'t>(caller: Syn<'t>) -> Option<String> {
    let mut between: Vec<Syn<'t>> = Vec::new();
    for node in std::iter::once(caller).chain(caller.around()) {
        if node.is(py::CLASS_DEFINITION) {
            return None;
        }
        if node.is(py::FUNCTION_DEFINITION) && is_method(node) {
            let first = receiver_parameter(node)?;
            // `owner = make` in a def between names its own local.
            let hides = |scope: &Syn<'t>| {
                takes(*scope, &first)
                    || *scope != caller
                        && scope.is(py::FUNCTION_DEFINITION)
                        && scope.facts().binds(&first)
            };
            // A closure may run after a write to the name.
            let is_hidden =
                between.iter().any(hides) || node != caller && rewrites_own(node, &first);
            return (!is_hidden).then_some(first);
        }
        if node.one_of(&[py::FUNCTION_DEFINITION, py::LAMBDA]) {
            between.push(node);
        }
    }
    None
}

/// `_scope_binds`: whether a def or a lambda takes `name`, or a lambda binds
/// it by `:=` in its body.
fn scope_binds(scope: Syn<'_>, body: Syn<'_>, name: &str) -> bool {
    let binds = |walrus: Syn<'_>| walrus_parts(walrus).0.is_some_and(|bound| bound == name);
    takes(scope, name) || scope.is(py::LAMBDA) && walruses_under(body).into_iter().any(binds)
}

/// `_comprehension_hides`: a comprehension that binds `name`, but for its
/// first iterable, which runs outside it.
fn hidden_by(comprehension: Syn<'_>, name: &str) -> Vec<Span> {
    let clauses = comprehension.named().into_iter();
    let clauses: Vec<Syn<'_>> = clauses
        .filter(|child| child.is(py::FOR_IN_CLAUSE))
        .collect();
    let binds = |clause: &Syn<'_>| {
        let target = clause.field(py::FIELD_LEFT);
        target.is_some_and(|target| target_binds(target, name))
    };
    if !clauses.iter().any(binds) {
        return Vec::new();
    }
    let (start, end) = (comprehension.start(), comprehension.end());
    match clauses[0].field(py::FIELD_RIGHT) {
        Some(first) => vec![(start, first.start()), (first.end(), end)],
        None => vec![(start, end)],
    }
}

/// `receiver_hidden_spans`: where in `caller` the name `receiver` is something
/// else's.
pub fn hidden_spans(caller: Syn<'_>, receiver: &str) -> Vec<Span> {
    let mut spans = Vec::new();
    let mut pending = caller.named();
    while let Some(node) = pending.pop() {
        if node.is(py::CLASS_DEFINITION) {
            continue;
        }
        if node.one_of(&[py::FUNCTION_DEFINITION, py::LAMBDA]) {
            let body = node.field(py::FIELD_BODY);
            if let Some(body) = body.filter(|body| scope_binds(node, *body, receiver)) {
                spans.push((body.start(), body.end()));
                continue;
            }
        }
        if node.one_of(&COMPREHENSIONS) {
            spans.extend(hidden_by(node, receiver));
        }
        pending.extend(node.named());
    }
    spans
}

/// `_methods`: the defs of a class's body, those in an `if`, a `try` or a
/// `with` of it too.
fn methods(body: Syn<'_>) -> Vec<Syn<'_>> {
    let mut found = Vec::new();
    let mut pending = body.named();
    while let Some(node) = pending.pop() {
        let defined = node.is(py::DECORATED_DEFINITION);
        let defined = defined.then(|| node.field(py::FIELD_DEFINITION)).flatten();
        let node = defined.unwrap_or(node);
        if node.is(py::FUNCTION_DEFINITION) {
            found.push(node);
        } else if !node.is(py::CLASS_DEFINITION) {
            pending.extend(node.named());
        }
    }
    found
}

/// `_written_targets`: what a statement or an `as` of a `with` writes.
fn written_targets(node: Syn<'_>) -> Vec<Syn<'_>> {
    if node.one_of(&LEFT_BINDERS) {
        return node.field(py::FIELD_LEFT).into_iter().collect();
    }
    if node.is(py::AS_PATTERN_TARGET) {
        return node.named();
    }
    Vec::new()
}

/// `_receiver_attributes`: the attributes of `receiver` that `target` writes.
fn add_attributes(target: Syn<'_>, receiver: &str, names: &mut HashSet<String>) {
    let mut pending = vec![target];
    while let Some(node) = pending.pop() {
        if node.is(py::ATTRIBUTE) {
            let object = node.field(py::FIELD_OBJECT);
            if object.is_some_and(|object| object.spells(receiver)) {
                let name = node.field_text(py::FIELD_ATTRIBUTE);
                names.extend(name.map(|name| name.into_owned()));
            }
        } else if node.one_of(&CONTAINERS) {
            pending.extend(node.named());
        }
    }
}

/// `instance_attribute_names`: the attributes a class's methods write on their
/// receiver, each of which is found before a method of its name.
pub fn instance_attributes(class: Syn<'_>) -> HashSet<String> {
    let mut names = HashSet::new();
    let body = class.field(py::FIELD_BODY);
    for method in body.map(methods).unwrap_or_default() {
        let Some(receiver) = receiver_parameter(method) else {
            continue;
        };
        let mut pending = method.children();
        while let Some(node) = pending.pop() {
            if node.is(py::CLASS_DEFINITION) {
                continue;
            }
            for target in written_targets(node) {
                add_attributes(target, &receiver, &mut names);
            }
            pending.extend(node.children());
        }
    }
    names
}
