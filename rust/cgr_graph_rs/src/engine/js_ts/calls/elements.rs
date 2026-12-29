//! The class of one element of what a receiver holds: `items[0].render()`
//! calls the element's method, not one of whatever holds the elements
//! (`indexed_receivers.py`).

use std::collections::HashMap;

use tree_sitter::Node;

use super::bindings::{is_word, visible, written, CallerScope};
use super::nodes::DOT;
use super::receivers::Scene;
use super::resolver::{holder_of, Resolver};
use super::types::{member_of, Types, LIST_OPEN};
use crate::engine::go::extract::named_children;
use crate::engine::ignore::python_str::{is_space, strip};
use crate::engine::js_ts::extract::kind_in;
use crate::engine::js_ts::syntax as sx;
use crate::engine::merge::Label;

const CLASSES: [&str; 2] = [sx::CLASS_DECLARATION, sx::ABSTRACT_CLASS_DECLARATION];
/// An index that names a property, not an element
/// (`cs.TS_PROPERTY_NAME_INDEX_TYPES`).
const PROPERTY_NAMES: [&str; 2] = [sx::STRING, sx::TEMPLATE_STRING];
/// The generics whose instances hold elements. One pattern reads them in
/// every language, so Rust's stands among them.
const SEQUENCES: [&str; 4] = ["List", "Array", "ReadonlyArray", "Vec"];
/// What a method's own instance is named.
const SELVES: [&str; 2] = ["this", "self"];
const LIST_CLOSE: char = ']';
const ARRAY: &str = "[]";
const ARROW: &str = "->";

/// The written types of each class's fields, by the names of the classes
/// around it; empty for one written with several.
pub(super) type FieldTypes = HashMap<String, HashMap<String, String>>;

/// `_field_index`.
fn field_types(root: Node<'_>, source: &[u8]) -> FieldTypes {
    let mut classes = FieldTypes::new();
    let mut waiting = vec![(root, String::new())];
    while let Some((node, mut owner)) = waiting.pop() {
        if kind_in(node, &CLASSES) {
            let name = written(node.child_by_field_name(sx::FIELD_NAME), source);
            owner = if owner.is_empty() {
                name
            } else {
                member_of(&owner, &name)
            };
            classes.entry(owner.clone()).or_default();
        } else if let Some(fields) = classes.get_mut(&owner).filter(|_| !owner.is_empty()) {
            if let Some((name, spelling)) = typed_field(node, source) {
                let known = fields.entry(name).or_insert_with(|| spelling.clone());
                if *known != spelling {
                    known.clear();
                }
            }
        }
        waiting.extend(
            named_children(node)
                .into_iter()
                .map(|child| (child, owner.clone())),
        );
    }
    classes
}

fn typed_field(node: Node<'_>, source: &[u8]) -> Option<(String, String)> {
    if node.kind() != sx::PUBLIC_FIELD_DEFINITION {
        return None;
    }
    let annotation = written(node.child_by_field_name(sx::FIELD_TYPE), source);
    let spelling = annotation.trim_start_matches([':', ' ']);
    let name = node.child_by_field_name(sx::FIELD_NAME)?;
    (!spelling.is_empty()).then(|| (written(Some(name), source), spelling.to_owned()))
}

/// `_element`: what an array type holds: `Item[]`, `Array<Item>`.
fn element_of(spelling: &str) -> Option<&str> {
    let is_named = |name: &&str| {
        !name.is_empty()
            && name
                .chars()
                .all(|character| is_word(character) || character == DOT)
    };
    if let Some(held) = spelling.strip_suffix(LIST_CLOSE) {
        let held = held.trim_end_matches(is_space).strip_suffix('[')?;
        return Some(held.trim_end_matches(is_space)).filter(is_named);
    }
    let (sequence, held) = spelling.strip_suffix('>')?.split_once('<')?;
    let is_sequence = SEQUENCES.contains(&sequence.trim_end_matches(is_space));
    Some(strip(held)).filter(|held| is_sequence && is_named(held))
}

/// `RECEIVER`: a plain name, or one member of a plain name.
fn container_parts(container: &str) -> Option<(Option<&str>, &str)> {
    let is_named = |name: &str| !name.is_empty() && name.chars().all(is_word);
    if is_named(container) {
        return Some((None, container));
    }
    let (holder, name) = container
        .split_once(DOT)
        .or_else(|| container.split_once(ARROW))?;
    let holder = holder.trim_end_matches(is_space);
    let name = name.trim_start_matches(is_space);
    (is_named(holder) && is_named(name)).then_some((Some(holder), name))
}

/// `access`: what holds the element a call is on, and the member it calls.
fn selection<'t>(call: Node<'t>, source: &[u8]) -> Option<(String, String)> {
    let callee = call
        .child_by_field_name(sx::FIELD_FUNCTION)
        .filter(|_| call.kind() == sx::CALL_EXPRESSION)
        .filter(|callee| callee.named_child_count() > 1)?;
    let parts = named_children(callee);
    let receiver = parts
        .first()
        .filter(|receiver| receiver.kind() == sx::SUBSCRIPT_EXPRESSION)?;
    receiver
        .child_by_field_name(sx::FIELD_INDEX)
        .filter(|index| !kind_in(*index, &PROPERTY_NAMES))?;
    let container = written(receiver.named_child(0), source);
    Some((container, written(parts.last().copied(), source)))
}

impl<'c, 't> Resolver<'c, 't> {
    /// `_element_callee`: the method of the element's class, where the call's
    /// container says which that is; else what the call's name resolved to,
    /// but for the caller itself guessed.
    pub(super) fn element_callee(
        &self,
        scene: &Scene<'_, 't>,
        call: Node<'t>,
        types: &Types,
        found: Option<String>,
    ) -> Option<String> {
        let Some((container, member)) = selection(call, self.typer.source()) else {
            return found;
        };
        let element = self
            .element(scene, call, &container, types)
            .filter(|element| !element.is_empty());
        if let Some(element) = element {
            let owner = self.element_owner(scene, &element);
            return self.exactly(&owner, &member);
        }
        found.filter(|found| found != scene.qualified_name || !self.is_guessing())
    }

    /// `Elements.element`: the element type of what a name of the caller, or
    /// a field of its instance, holds.
    fn element(
        &self,
        scene: &Scene<'_, 't>,
        call: Node<'t>,
        container: &str,
        types: &Types,
    ) -> Option<String> {
        let (holder, name) = container_parts(container)?;
        let scope = scene
            .scope
            .get_or_init(|| CallerScope::new(self.typer.file, scene.node));
        let element = match holder {
            None => local_element(scope, name, call.start_byte(), types),
            Some(holder) => {
                let class = scene.class_context.filter(|_| SELVES.contains(&holder))?;
                element_of(self.field_type(class, name)?).map(str::to_owned)
            }
        };
        element.filter(|element| !scope.hidden.contains(element))
    }

    /// `_field_type`: the type a class's field is written with.
    fn field_type(&self, class: &str, name: &str) -> Option<&str> {
        let classes = self
            .field_types
            .get_or_init(|| field_types(self.typer.file.root, self.typer.source()));
        let mut path = class;
        loop {
            if let Some(fields) = classes.get(path) {
                return fields.get(name).map(String::as_str);
            }
            path = path.split_once(DOT)?.1;
        }
    }

    /// `_element_owner`: the class or the interface an element's type names.
    fn element_owner(&self, scene: &Scene<'_, 't>, name: &str) -> String {
        let module_qn = self.module_qn();
        let around = scene.class_context.map_or(module_qn, holder_of);
        let is_type = |found: &String| {
            matches!(
                self.view().label(found),
                Some(Label::Class | Label::Interface)
            )
        };
        [around, module_qn]
            .map(|scope| member_of(scope, name))
            .into_iter()
            .find(is_type)
            .or_else(|| self.typer.type_named(name))
            .unwrap_or_else(|| name.to_owned())
    }
}

/// `Elements._bare`.
fn local_element(scope: &CallerScope<'_>, name: &str, at: usize, types: &Types) -> Option<String> {
    let rebound = scope.locals.get(name).and_then(|held| visible(held, at));
    if rebound.is_some_and(|rebound| rebound.node.is_none()) {
        // A closure's own parameter, which the caller's types leave out.
        return None;
    }
    let held = types.get(name).map_or("", String::as_str);
    // What a `for..of` reads too: it records literals of one kind of element,
    // and leaves out a local `Array`.
    let marked = held.strip_prefix(LIST_OPEN);
    if let Some(element) = marked.and_then(|marked| marked.strip_suffix(LIST_CLOSE)) {
        return Some(element.to_owned());
    }
    let written = scope.parameters.get(name).filter(|_| rebound.is_none());
    let spelling = match written {
        None => held,
        Some(written) => Some(written.as_str()).filter(|written| written.ends_with(ARRAY))?,
    };
    element_of(spelling).map(str::to_owned)
}
