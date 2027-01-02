//! The class of one element of what a receiver holds: `items[0].run()` calls
//! the element's method, not one of whatever holds the elements
//! (`indexed_receivers.py`).

use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use super::generics::{caller_locals, typed_parameters, visible_type_parameters, written, Local};
use super::text::{joined, DOT};
use crate::engine::generics::{container_parts, is_word, visible};
use crate::engine::ignore::python_str::strip;
use crate::engine::py::syntax as py;
use crate::engine::py::types::syntax_node::Syn;
use crate::engine::py::types::Types;
use crate::engine::py::Interpreter;

/// What an annotation names a list by (`PY_LIST`).
const LISTS: [&str; 3] = ["list", "List", "Sequence"];
const TYPING: &str = "typing.";
/// What a method's own instance is named (`indexed_receivers.SELF`).
const SELVES: [&str; 2] = ["this", "self"];
const OWN_ATTRIBUTE: &str = "self.";

/// A call on one element of `container` (`Access`).
pub struct Selection {
    pub container: String,
    pub member: String,
    is_slice: bool,
}

impl Selection {
    /// `access`.
    pub fn of(call: Syn<'_>) -> Option<Self> {
        let function = call.field(py::FIELD_FUNCTION).filter(|_| call.is(py::CALL));
        let parts = function?.named();
        let [receiver, .., member] = parts.as_slice() else {
            return None;
        };
        let receiver = Some(receiver).filter(|receiver| receiver.is(py::SUBSCRIPT))?;
        let inside = receiver.named();
        Some(Selection {
            container: written(Some(*inside.first()?)),
            member: written(Some(*member)),
            is_slice: inside.iter().any(|index| index.is(py::SLICE)),
        })
    }
}

/// The types each class of a file writes its attributes with, by the names of
/// the classes around it; empty for one that is written with several.
pub type FieldTypes = HashMap<String, HashMap<String, String>>;

/// `_field_index`.
pub fn field_types(root: Syn<'_>) -> FieldTypes {
    let mut classes = FieldTypes::new();
    let mut waiting: Vec<(Syn<'_>, Rc<str>)> = vec![(root, "".into())];
    while let Some((node, mut owner)) = waiting.pop() {
        if node.is(py::CLASS_DEFINITION) {
            let name = written(node.field(py::FIELD_NAME));
            owner = match &*owner {
                "" => name.into(),
                owner => joined(owner, &name).into(),
            };
            classes.entry(owner.to_string()).or_default();
        } else if let Some((name, spelling)) = (!owner.is_empty())
            .then(|| declared_attribute(node))
            .flatten()
        {
            let fields = classes.entry(owner.to_string()).or_default();
            let known = fields.entry(name).or_insert_with(|| spelling.clone());
            if *known != spelling {
                known.clear();
            }
        }
        let below = node.named().into_iter();
        waiting.extend(below.map(|child| (child, Rc::clone(&owner))));
    }
    classes
}

/// `_declared_fields`: the attribute an assignment writes, and the type it is
/// written with.
fn declared_attribute(node: Syn<'_>) -> Option<(String, String)> {
    let target = node
        .is(py::ASSIGNMENT)
        .then(|| written(node.field(py::FIELD_LEFT)))?;
    let name = target.strip_prefix(OWN_ATTRIBUTE)?;
    Some((name.to_owned(), written(node.field(py::FIELD_TYPE))))
}

/// `_field_type`: the type a class's attribute is written with.
pub fn field_type<'t>(classes: &'t FieldTypes, class_qn: &str, name: &str) -> Option<&'t str> {
    let mut path = class_qn;
    while !path.is_empty() {
        if let Some(fields) = classes.get(path) {
            return fields.get(name).map(String::as_str);
        }
        path = path.split_once(DOT)?.1;
    }
    None
}

/// `_element`: what a `list[Item]` holds.
fn element_of(spelling: &str) -> Option<&str> {
    let (list, held) = spelling.strip_suffix(']')?.split_once('[')?;
    let is_list = LISTS.contains(&list.strip_prefix(TYPING).unwrap_or(list));
    let held = strip(held);
    let is_named = |character: char| is_word(character) || character == DOT;
    (is_list && !held.is_empty() && held.chars().all(is_named)).then_some(held)
}

/// What a caller's names are read from (`_Locals`).
pub struct Scope<'f> {
    parameters: HashMap<String, String>,
    locals: HashMap<String, Vec<Local<'f>>>,
    /// The type parameters it reads, which stand for no class.
    hidden: HashSet<String>,
}

impl<'f> Scope<'f> {
    pub fn new(caller: Syn<'f>, interpreter: &dyn Interpreter) -> Self {
        let mut locals: HashMap<String, Vec<Local<'f>>> = HashMap::new();
        let body = caller.field(py::FIELD_BODY);
        let written = body.map(|body| caller_locals(body, interpreter));
        for local in written.into_iter().flatten() {
            locals.entry(local.name.clone()).or_default().push(local);
        }
        Scope {
            parameters: typed_parameters(caller).into_iter().collect(),
            locals,
            hidden: visible_type_parameters(caller),
        }
    }

    /// `Elements.element`: the type of one element of what a name of the
    /// caller, or an attribute of its instance, holds at `at`. `field` reads
    /// what an attribute of its class is written with.
    pub fn element(
        &self,
        selection: &Selection,
        at: usize,
        types: &Types,
        field: impl FnOnce(&str) -> Option<String>,
    ) -> Option<String> {
        if selection.is_slice {
            return None;
        }
        let (holder, name) = container_parts(&selection.container)?;
        let spelling = match holder {
            None => self.spelling(name, at, types)?.to_owned(),
            Some(holder) if SELVES.contains(&holder) => field(name)?,
            Some(_) => return None,
        };
        let element = element_of(&spelling)?;
        (!self.hidden.contains(element)).then(|| element.to_owned())
    }

    /// `Elements._bare`: the type a name has at `at`, as it is written.
    fn spelling<'s>(&'s self, name: &str, at: usize, types: &'s Types) -> Option<&'s str> {
        let rebound = self.locals.get(name).and_then(|held| visible(held, at));
        // What a lambda's own parameter holds, the caller's types leave out.
        let is_parameter = rebound.is_some_and(|rebound| rebound.node.is_none());
        let annotated = self.parameters.get(name).filter(|_| rebound.is_none());
        let found = annotated.or_else(|| types.get(name));
        found.map(String::as_str).filter(|_| !is_parameter)
    }
}
