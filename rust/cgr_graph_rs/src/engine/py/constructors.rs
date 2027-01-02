//! What the constructors of a file's classes keep of what they are given
//! (`constructor_fields` in `codebase_rag/parsers/py/constructor_fields.py`,
//! and the walk over the classes in `call_processor.py`): a call of
//! `self.handler()` runs whatever the instance was made with, so the calls
//! that make one have to be told which attribute each argument ends up in.

use std::collections::HashMap;

use tree_sitter::Node;

use super::calls::dispatch::INIT;
use super::props::parameter_name;
use super::syntax as py;
use super::types::returns::{CLS, SELF};
use crate::engine::go::extract::{children, named_children, text};

const DOT: char = '.';
/// What a store in the constructor is not read through.
pub(super) const NESTED: [&str; 3] = [
    py::FUNCTION_DEFINITION,
    py::CLASS_DEFINITION,
    py::DECORATED_DEFINITION,
];

/// The constructor of a class that no function holds.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Constructor {
    /// The parameters of `__init__` without its receiver, or the annotated
    /// names in the body of a class without one, a dataclass's among them.
    pub parameters: Vec<String>,
    /// The attribute a parameter is kept in, where its name is another.
    pub attributes: HashMap<String, String>,
}

impl Constructor {
    pub(super) fn of(body: Node<'_>, source: &[u8]) -> Constructor {
        let Some(init) = initializer(body, source) else {
            return Constructor {
                parameters: annotated(body, source),
                attributes: HashMap::new(),
            };
        };
        let parameters = parameters(init, source);
        Constructor {
            attributes: renamed(init, source, &parameters),
            parameters,
        }
    }

    /// The attribute that keeps the argument `parameter`.
    pub fn attribute<'c>(&'c self, parameter: &'c str) -> &'c str {
        self.attributes
            .get(parameter)
            .map_or(parameter, |kept| kept)
    }
}

/// The constructors of a file's classes, each by the class's name below its
/// module's, in the order Python reads them: of two that share a name, the
/// last of them counts.
pub fn constructors(root: Node<'_>, source: &[u8]) -> Vec<(String, Constructor)> {
    let mut found = Vec::new();
    let mut pending: Vec<(Node<'_>, Option<String>)> = children(root)
        .into_iter()
        .map(|child| (child, None))
        .collect();
    while let Some((node, around)) = pending.pop() {
        let mut below = around;
        let mut inner = node;
        match node.kind() {
            py::FUNCTION_DEFINITION => continue,
            py::CLASS_DEFINITION => {
                let name = node.child_by_field_name(py::FIELD_NAME);
                let name = name.map(|name| text(name, source));
                let name = name.filter(|name| !name.is_empty());
                let (Some(name), Some(body)) = (name, node.child_by_field_name(py::FIELD_BODY))
                else {
                    continue;
                };
                let name = match &below {
                    Some(outer) => format!("{outer}{DOT}{name}"),
                    None => name,
                };
                found.push((name.clone(), Constructor::of(body, source)));
                below = Some(name);
                inner = body;
            }
            _ => {}
        }
        pending.extend(
            children(inner)
                .into_iter()
                .map(|child| (child, below.clone())),
        );
    }
    found
}

/// `has_init_method`.
pub(super) fn has_initializer(body: Node<'_>, source: &[u8]) -> bool {
    initializer(body, source).is_some()
}

/// `_find_init_method`.
fn initializer<'t>(body: Node<'t>, source: &[u8]) -> Option<Node<'t>> {
    let methods = children(body).into_iter().map(|child| {
        let decorated = child.kind() == py::DECORATED_DEFINITION;
        let definition = decorated.then(|| child.child_by_field_name(py::FIELD_DEFINITION));
        definition.flatten().unwrap_or(child)
    });
    let mut methods = methods.filter(|method| method.kind() == py::FUNCTION_DEFINITION);
    methods.find(|method| {
        let name = method.child_by_field_name(py::FIELD_NAME);
        name.is_some_and(|name| text(name, source) == INIT)
    })
}

/// `python_parameter_names`.
pub(super) fn parameters(function: Node<'_>, source: &[u8]) -> Vec<String> {
    let list = function.child_by_field_name(py::FIELD_PARAMETERS);
    let list = list.map(named_children).unwrap_or_default().into_iter();
    let names = list.filter_map(|parameter| parameter_name(parameter, source));
    let mut names = names.peekable();
    names.next_if(|first| first == SELF || first == CLS);
    names.collect()
}

/// The attribute that `target` is where it is one of the instance's.
fn of_instance(target: Node<'_>, source: &[u8]) -> Option<String> {
    let written = (target.kind() == py::ATTRIBUTE).then(|| text(target, source))?;
    let attribute = written.strip_prefix(SELF)?.strip_prefix(DOT)?;
    Some(attribute.to_owned())
}

/// `_param_attrs`: what `self.attribute = parameter` renames.
fn renamed(init: Node<'_>, source: &[u8], parameters: &[String]) -> HashMap<String, String> {
    let mut found = HashMap::new();
    let body = init.child_by_field_name(py::FIELD_BODY);
    let mut pending = body.map(children).unwrap_or_default();
    while let Some(node) = pending.pop() {
        if NESTED.contains(&node.kind()) {
            continue;
        }
        if node.kind() == py::ASSIGNMENT {
            let target = node.child_by_field_name(py::FIELD_LEFT);
            let attribute = target.and_then(|target| of_instance(target, source));
            let value = node.child_by_field_name(py::FIELD_RIGHT);
            let value = value.filter(|value| value.kind() == py::IDENTIFIER);
            let value = value.map(|value| text(value, source));
            if let (Some(attribute), Some(value)) = (attribute, value) {
                if parameters.contains(&value) && attribute != value {
                    found.insert(value, attribute);
                }
            }
        }
        pending.extend(children(node));
    }
    found
}

/// `_annotated_field_names`.
fn annotated(body: Node<'_>, source: &[u8]) -> Vec<String> {
    let statements = children(body).into_iter();
    let statements = statements.filter(|child| child.kind() == py::EXPRESSION_STATEMENT);
    let names = statements.filter_map(|statement| {
        let assignment = named_children(statement).into_iter().next()?;
        let assignment = Some(assignment).filter(|first| first.kind() == py::ASSIGNMENT)?;
        assignment.child_by_field_name(py::FIELD_TYPE)?;
        let name = assignment.child_by_field_name(py::FIELD_LEFT)?;
        (name.kind() == py::IDENTIFIER).then(|| text(name, source))
    });
    names.filter(|name| !name.is_empty()).collect()
}

#[cfg(test)]
mod tests;
