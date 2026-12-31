//! Which of its parameters a function calls, and where
//! (`callable_parameter_indices` and `callable_parameter_invocations` in
//! `codebase_rag/parsers/utils.py`): the callable flow follows what a call
//! hands over to there (`engine::callable_flow`).

use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use tree_sitter::Node;

use super::extract::kind_in;
use super::syntax as sx;
use crate::engine::go::extract::{named_children, text};

/// What holds a parameter with its type (`cs.JS_TS_TYPED_PARAMETER_TYPES`).
const TYPED_PARAMETERS: [&str; 2] = [sx::REQUIRED_PARAMETER, sx::OPTIONAL_PARAMETER];
/// The functions that can call a parameter of the one around them, but for
/// one they have themselves (`cs.JS_TS_CALLABLE_CLOSURE_TYPES`).
const CLOSURES: [&str; 3] = [
    sx::ARROW_FUNCTION,
    sx::FUNCTION_EXPRESSION,
    sx::FUNCTION_DECLARATION,
];

/// `js_ts_parameter_names`: the parameters that are a name, in order. A
/// pattern takes a value apart, and holds no function that is handed over.
pub fn parameter_names(function: Node<'_>, source: &[u8]) -> Vec<String> {
    let named = |parameter: Node<'_>| {
        let written = if kind_in(parameter, &TYPED_PARAMETERS) {
            parameter.child_by_field_name(sx::FIELD_PATTERN)?
        } else {
            parameter
        };
        (written.kind() == sx::IDENTIFIER)
            .then(|| text(written, source))
            .filter(|name| !name.is_empty())
    };
    match function.child_by_field_name(sx::FIELD_PARAMETERS) {
        Some(parameters) => named_children(parameters)
            .into_iter()
            .filter_map(named)
            .collect(),
        None => function
            .child_by_field_name(sx::FIELD_PARAMETER)
            .and_then(named)
            .into_iter()
            .collect(),
    }
}

/// The calls of each parameter a function's body makes by its bare name, in
/// source order. A function in it that has a parameter of the name calls its
/// own, and a class's members are never read.
pub fn parameter_invocations<'t>(
    function: Node<'t>,
    source: &[u8],
) -> HashMap<String, Vec<Node<'t>>> {
    let mut found: HashMap<String, Vec<Node<'t>>> = HashMap::new();
    let names: HashSet<String> = parameter_names(function, source).into_iter().collect();
    let Some(body) = function
        .child_by_field_name(sx::FIELD_BODY)
        .filter(|_| !names.is_empty())
    else {
        return found;
    };
    let mut pending = vec![(body, Rc::new(names))];
    while let Some((node, names)) = pending.pop() {
        for child in named_children(node) {
            if child.named_child_count() == 0 || child.kind() == sx::CLASS_DECLARATION {
                continue;
            }
            if let Some(name) = called_name(child, source).filter(|name| names.contains(name)) {
                found.entry(name).or_default().push(child);
            }
            let names = if kind_in(child, &CLOSURES) {
                left_by(&names, child, source)
            } else {
                Rc::clone(&names)
            };
            if !names.is_empty() {
                pending.push((child, names));
            }
        }
    }
    for calls in found.values_mut() {
        calls.sort_by_key(Node::start_byte);
    }
    found
}

/// The names that still are the outer function's in a function within it.
fn left_by(names: &Rc<HashSet<String>>, closure: Node<'_>, source: &[u8]) -> Rc<HashSet<String>> {
    let own = parameter_names(closure, source);
    if !own.iter().any(|name| names.contains(name)) {
        return Rc::clone(names);
    }
    let left = names.iter().filter(|name| !own.contains(name));
    Rc::new(left.cloned().collect())
}

/// `_bare_call_name`: the name of a call by a name alone.
fn called_name(call: Node<'_>, source: &[u8]) -> Option<String> {
    if call.kind() != sx::CALL_EXPRESSION {
        return None;
    }
    call.child_by_field_name(sx::FIELD_FUNCTION)
        .filter(|callee| callee.kind() == sx::IDENTIFIER)
        .map(|callee| text(callee, source))
}

/// The parameters a function calls, each with its place among those that
/// are a name.
pub fn invoked_parameters(function: Node<'_>, source: &[u8]) -> Vec<(String, usize)> {
    let invocations = parameter_invocations(function, source);
    let mut invoked: Vec<(String, usize)> = Vec::new();
    if invocations.is_empty() {
        return invoked;
    }
    for (place, name) in parameter_names(function, source).into_iter().enumerate() {
        if !invocations.contains_key(&name) {
            continue;
        }
        // Of two parameters of one name the last is the one the body sees.
        match invoked.iter_mut().find(|(known, _)| *known == name) {
            Some(known) => known.1 = place,
            None => invoked.push((name, place)),
        }
    }
    invoked
}
