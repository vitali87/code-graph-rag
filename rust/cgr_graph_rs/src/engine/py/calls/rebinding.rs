//! Whether a method's `self = Other()` can run before a call of it
//! (`receiver_rebinding` in `codebase_rag/parsers/py/receiver_rebinding.py`).
//! The type map is of the whole method, and a call that runs before still runs
//! on the instance.

use crate::engine::py::syntax as py;
use crate::engine::py::types::scopes::NESTED_SCOPES;
use crate::engine::py::types::syntax_node::Syn;

const DOT: &str = ".";
const QUOTES: [char; 2] = ['"', '\''];
/// A `type[A]` is the class itself (`cs.PY_CLASS_OBJECT_TYPES`).
const CLASS_OBJECTS: [&str; 2] = ["type", "Type"];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Rebinding {
    /// On every path to the call.
    pub always: bool,
    /// On one at least.
    pub sometimes: bool,
}

/// `receiver_rebinding`: whether an assignment to `receiver` can run before
/// `call` in the def around it.
pub fn receiver_rebinding(call: Syn<'_>, receiver: &str) -> Rebinding {
    let mut rebinding = Rebinding::default();
    let Some(function) = function_around(call) else {
        return rebinding;
    };
    for assignment in assignments_to(function, receiver) {
        if assignment.end() <= call.start() {
            rebinding.sometimes = true;
            rebinding.always |= block_of(assignment).is_some_and(|block| holds(block, call));
        } else if shares_a_loop(assignment, call, function) {
            rebinding.sometimes = true;
        }
    }
    rebinding
}

/// `_enclosing_function`.
fn function_around(node: Syn<'_>) -> Option<Syn<'_>> {
    let scopes = [py::FUNCTION_DEFINITION, py::CLASS_DEFINITION];
    let scope = node.around().find(|around| around.one_of(&scopes));
    scope.filter(|scope| scope.is(py::FUNCTION_DEFINITION))
}

fn assignments_to<'f>(function: Syn<'f>, receiver: &str) -> Vec<Syn<'f>> {
    let mut found = Vec::new();
    let body = function.field(py::FIELD_BODY);
    let mut pending = body.map(Syn::named).unwrap_or_default();
    while let Some(node) = pending.pop() {
        if node.one_of(&NESTED_SCOPES) {
            continue;
        }
        let left = node.is(py::ASSIGNMENT).then(|| node.field(py::FIELD_LEFT));
        let is_name = |left: Syn<'f>| left.is(py::IDENTIFIER) && left.spells(receiver);
        if left.flatten().is_some_and(is_name) {
            found.push(node);
        }
        pending.extend(node.named());
    }
    found
}

/// `_statement_block`: the block the statement stands in; `a = self = X` nests
/// the inner assignment.
fn block_of(assignment: Syn<'_>) -> Option<Syn<'_>> {
    assignment.around().find(|around| around.is(py::BLOCK))
}

fn holds(outer: Syn<'_>, inner: Syn<'_>) -> bool {
    outer.start() <= inner.start() && inner.end() <= outer.end()
}

fn shares_a_loop<'f>(assignment: Syn<'f>, call: Syn<'f>, function: Syn<'f>) -> bool {
    let mut inside = call.around().take_while(|around| *around != function);
    inside.any(|around| {
        around.one_of(&[py::FOR_STATEMENT, py::WHILE_STATEMENT]) && holds(around, assignment)
    })
}

/// `receiver_annotation`: the class that the def around `call` annotates its
/// parameter `receiver` by, without quotes and arguments.
pub fn receiver_annotation(call: Syn<'_>, receiver: &str) -> Option<String> {
    let parameters = function_around(call)?.field(py::FIELD_PARAMETERS)?;
    let named = |parameter: &Syn<'_>| {
        let name = match parameter.kind() {
            py::TYPED_PARAMETER => {
                let mut children = parameter.children().into_iter();
                children.find(|child| child.is(py::IDENTIFIER))
            }
            py::TYPED_DEFAULT_PARAMETER => parameter.field(py::FIELD_NAME),
            _ => None,
        };
        name.is_some_and(|name| name.spells(receiver))
    };
    let parameter = parameters.named().into_iter().find(named)?;
    let annotation = parameter.field(py::FIELD_TYPE).map(Syn::text);
    Some(annotated_class(&annotation.unwrap_or_default()))
}

/// `_annotated_class`.
fn annotated_class(text: &str) -> String {
    let mut text = text;
    loop {
        let spelled = text.trim().trim_matches(QUOTES).trim();
        let (head, rest) = spelled.split_once('[').unwrap_or((spelled, ""));
        let head = head.trim();
        let name = head.rsplit(DOT).next().unwrap_or(head);
        if rest.is_empty() || !CLASS_OBJECTS.contains(&name) {
            return head.to_owned();
        }
        text = rest.rsplit_once(']').map_or(rest, |(inner, _)| inner);
    }
}
