//! What `self.x = ...` gives an attribute, where the assignment stands (the
//! instance variable methods of
//! `codebase_rag/parsers/py/variable_analyzer.py`).

use std::collections::HashSet;

use super::annotations::{annotation_text, is_identifier, reduce_optional, unquote_forward_refs};
use super::answers::Answered;
use super::containers::{iterated, BUILTINS};
use super::infer::Infer;
use super::literals::literal_type;
use super::pairs::{paired, without_comments, TARGETS};
use super::returns::{list_of, SELF_PREFIX};
use super::syntax_node::Syn;
use super::Types;
use crate::engine::ignore::python_str::strip;
use crate::engine::py::syntax as py;
use crate::engine::py::Interpreter;

const DOT: char = '.';
const COMMA: char = ',';
/// What stands before an attribute that takes the rest of an unpacking.
const STAR: [char; 2] = ['*', ' '];
const OPEN: char = '[';
const TYPING: &str = "typing.";
const UNION: &str = "Union[";
const NONE: &str = "None";
const OPTIONAL: &str = "Optional";

/// `_written_attribute`: the attribute of the receiver that a target writes,
/// also when it takes the rest of an unpacking (`*self.rest`).
pub fn written_attribute(target: Syn<'_>, prefix: &str) -> Option<String> {
    let starred = target.is(py::LIST_SPLAT_PATTERN).then(|| target.first());
    let target = starred.flatten().unwrap_or(target);
    let text = target.is(py::ATTRIBUTE).then(|| target.text())?;
    let name = text.trim_start_matches(STAR);
    name.starts_with(prefix).then(|| name.to_owned())
}

/// What an assignment gives an attribute.
#[derive(Clone, Copy)]
pub enum Given<'f> {
    Value(Syn<'f>),
    /// A value that no one place of an unpacking stands for.
    Unknown,
    /// `self.x: T` declares it, and gives it nothing.
    Nothing,
}

impl<'f> Given<'f> {
    pub fn value(self) -> Option<Syn<'f>> {
        match self {
            Given::Value(value) => Some(value),
            Given::Unknown | Given::Nothing => None,
        }
    }
}

/// `_self_assignment_pairs`: each attribute an assignment writes that starts
/// with `prefix`, and what it is given: the one on its left, or those of an
/// unpacking by their places. One that is written twice has the last value.
pub fn attribute_writes<'f>(assignment: Syn<'f>, prefix: &str) -> Vec<(String, Given<'f>)> {
    let Some(left) = assignment.field(py::FIELD_LEFT) else {
        return Vec::new();
    };
    let right = assignment.field(py::FIELD_RIGHT);
    if left.is(py::ATTRIBUTE) {
        let given = right.map_or(Given::Nothing, Given::Value);
        let name = written_attribute(left, prefix);
        return name.map(|name| (name, given)).into_iter().collect();
    }
    let Some(right) = right.filter(|_| left.one_of(&TARGETS)) else {
        return Vec::new();
    };
    let targets = without_comments(left);
    let values = paired(&targets, right);
    let mut writes: Vec<(String, Given<'f>)> = Vec::new();
    for (target, value) in targets.into_iter().zip(values) {
        let Some(name) = written_attribute(target, prefix) else {
            continue;
        };
        let given = value.map_or(Given::Unknown, Given::Value);
        match writes.iter_mut().find(|(known, _)| *known == name) {
            Some((_, last)) => *last = given,
            None => writes.push((name, given)),
        }
    }
    writes
}

/// `_attributes_bound_to_non_literals`: the `self.` attributes some assignment
/// gives a value other than a literal.
pub fn bound_to_non_literals(assignments: &[Syn<'_>]) -> HashSet<String> {
    let writes = assignments
        .iter()
        .flat_map(|assignment| attribute_writes(*assignment, SELF_PREFIX));
    let is_other = |given: &Given<'_>| match given {
        Given::Value(value) => literal_type(*value).is_none(),
        Given::Unknown => true,
        Given::Nothing => false,
    };
    writes
        .filter(|(_, given)| is_other(given))
        .map(|(name, _)| name)
        .collect()
}

/// `_optional_member`: the one type an optional annotation allows besides
/// None, or the annotation itself when it is no union.
fn optional_member(annotation: Syn<'_>) -> Option<Syn<'_>> {
    let inner = annotation.is(py::TYPE).then(|| annotation.first());
    let node = inner.flatten().unwrap_or(annotation);
    match node.kind() {
        py::BINARY_OPERATOR => {
            let left = node.field(py::FIELD_LEFT)?;
            let right = node.field(py::FIELD_RIGHT)?;
            let is_none = |member: &Syn<'_>| member.is(py::NONE);
            match (is_none(&left), is_none(&right)) {
                (true, false) => Some(right),
                (false, true) => Some(left),
                _ => None,
            }
        }
        py::GENERIC_TYPE => {
            let children = node.named();
            let arguments = children.iter().find(|child| child.is(py::TYPE_PARAMETER));
            let is_optional = children.first().is_some_and(|head| head.spells(OPTIONAL));
            match arguments.filter(|_| is_optional) {
                Some(arguments) => arguments.only(),
                None => Some(node),
            }
        }
        _ => Some(node),
    }
}

/// `_builtin_annotation`: the builtin an annotation names, optional or not.
fn builtin_annotation(annotation: Syn<'_>) -> Option<String> {
    let text = optional_member(annotation)?.text();
    let name = strip(text.split(OPEN).next().unwrap_or_default());
    BUILTINS.contains(&name).then(|| name.to_owned())
}

/// `T` of `Union[T, None]`.
fn optional_union(annotation: &str) -> Option<&str> {
    let text = annotation.strip_prefix(TYPING).unwrap_or(annotation);
    let (member, none) = text
        .strip_prefix(UNION)?
        .strip_suffix(']')?
        .split_once(COMMA)?;
    let is_plain = !member.is_empty() && !member.contains([OPEN, ']']);
    (is_plain && strip(none) == NONE && none.ends_with(NONE)).then_some(member)
}

/// `_attribute_annotation_type`: the type a class-level annotation gives
/// `self.<name>`: a class's name, or `list[T]` for a homogeneous container.
pub fn declared_type(annotation: &str, interpreter: &dyn Interpreter) -> Option<String> {
    let text = reduce_optional(annotation);
    if let Some((_, element)) = iterated(text, interpreter) {
        let element = reduce_optional(element?);
        return is_identifier(element, interpreter).then(|| list_of(element));
    }
    is_identifier(text, interpreter).then(|| text.to_owned())
}

/// The assignments a caller reads together, and how it writes the attributes:
/// the receiver's name with a dot, and those of them that some assignment
/// gives a value other than a literal, which a literal then does not type: the
/// map holds one type for each, wherever it is read.
pub struct Writes<'w> {
    pub prefix: &'w str,
    pub rebound: &'w HashSet<String>,
}

impl<'f> Infer<'f> {
    /// `_infer_instance_variable_types_from_assignments`.
    pub fn type_self_attributes(
        &self,
        assignments: &[Syn<'f>],
        types: &mut Types,
        module_qn: &str,
    ) -> Answered<()> {
        let rebound = bound_to_non_literals(assignments);
        let writes = Writes {
            prefix: SELF_PREFIX,
            rebound: &rebound,
        };
        for assignment in assignments {
            self.type_self_assignment(*assignment, types, module_qn, &writes)?;
        }
        Ok(())
    }

    /// `_process_self_assignment`: type the attributes one assignment writes.
    pub fn type_self_assignment(
        &self,
        assignment: Syn<'f>,
        types: &mut Types,
        module_qn: &str,
        writes: &Writes<'_>,
    ) -> Answered<()> {
        let annotation = assignment.field(py::FIELD_TYPE);
        for (name, written) in attribute_writes(assignment, writes.prefix) {
            if let Some(annotation) = annotation {
                match self.annotated_attribute(annotation, module_qn) {
                    Some(found) => types.insert(name, found),
                    None => types.remove(&name),
                };
                continue;
            }
            let Some(written) = written.value() else {
                continue;
            };
            let found = self.value_type(written, module_qn, Some(assignment))?;
            let found = found.filter(|found| !found.is_empty()).or_else(|| {
                // `self.x = param` carries the parameter's type along, where
                // its annotation names one.
                let held = written.is(py::IDENTIFIER).then(|| written.text())?;
                let held = types.get(held.as_ref()).filter(|held| !held.is_empty());
                held.cloned()
            });
            let found = found.or_else(|| {
                let is_literal = !writes.rebound.contains(&name);
                is_literal.then(|| self.literal_value_type(written, module_qn))?
            });
            if let Some(found) = found {
                types.insert(name, found);
            }
        }
        Ok(())
    }

    /// `_annotated_attribute_type`.
    fn annotated_attribute(&self, annotation: Syn<'f>, module_qn: &str) -> Option<String> {
        let text = annotation_text(annotation).unwrap_or_default();
        let mut text = unquote_forward_refs(text, self.view.interpreter);
        if let Some(member) = optional_union(&text) {
            text = format!("{member} | {NONE}");
        }
        let named = (!text.is_empty()).then(|| self.annotated_name_type(&text));
        let named = named.flatten().filter(|named| !named.is_empty());
        let element = self.element_type(named.as_deref().unwrap_or(&text), module_qn);
        if let Some(element) = element.filter(|element| !element.is_empty()) {
            // Only the element can name a class of the project.
            let class = self.project_class(&element, module_qn);
            return Some(list_of(&class.unwrap_or(element)));
        }
        let named = named.and_then(|named| {
            if named.contains(DOT) && self.project_class(&named, module_qn).is_none() {
                // `models.Store`, by the module's imports.
                return self.dotted_class(&named, module_qn, false);
            }
            Some(named)
        });
        named
            .filter(|named| self.project_class(named, module_qn).is_some())
            .or_else(|| builtin_annotation(annotation))
    }
}
