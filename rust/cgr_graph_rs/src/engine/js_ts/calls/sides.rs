//! A class's two namespaces, what its instances have and what the class
//! object has (`static_member`, `member_sides`, `keeps_static` of
//! `JsTypeInferenceEngine`), and which definition a member read off either
//! runs (`_js_instance_member`, `_js_static_member_target` and their like in
//! `call_resolver.py`); and the members a file gives each constructor
//! function's prototype (`prototype_members` in `prototypes.py`).

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

use tree_sitter::Node;

use super::locals::JAVASCRIPT_CLASSES;
use super::nodes::{
    class_body_at, field_text, is_static_member, preorder, receiver_operand, CALLABLES, DOT,
    FIELDS, REBINDING,
};
use super::types::{member_of, Typer};
use super::view::remembered;
use crate::engine::go::extract::{children, named_children, text};
use crate::engine::js_ts::extract::{arrow_binding_name, kind_in};
use crate::engine::js_ts::extras::natural_qn;
use crate::engine::js_ts::prototypes::{assigned_member, Prototypes};
use crate::engine::js_ts::syntax as sx;
use crate::engine::merge::registry::last_part;

const CONSTRUCTOR: &str = "constructor";
const NEW: &str = "new";
/// The receiver prefix of an instance's own member
/// (`cs.JS_THIS_CALL_PREFIX`).
pub const THIS_PREFIX: &str = "this.";
/// Between a duplicate's name and its line.
const DUP_MARKER: char = '@';

/// Whether a class declares a member for its instances, and whether it
/// declares a static one.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Sides {
    pub instance: bool,
    pub is_static: bool,
}

/// What a class's own body says of its members, by name.
#[derive(Debug, Default)]
pub struct ClassMembers {
    /// Each property's sides, but for a `declare` field, which emits none
    /// (`member_sides` with `runtime`).
    sides: HashMap<String, Sides>,
    /// Each member's sides as TypeScript reads the class, `declare` fields
    /// too (`member_sides`).
    declared: HashMap<String, Sides>,
    /// Each static member's name with the line of its body, None for one
    /// that is no function (`static_member`).
    statics: HashMap<String, Option<usize>>,
    /// The statics the constructor stores on the instance
    /// (`keeps_static`).
    kept: HashSet<String>,
}

/// The names a file gives each constructor function's prototype, by the
/// function's.
pub type PrototypeMembers = HashMap<String, HashSet<String>>;

/// The node that names a class member: `name` of a method or a TypeScript
/// field, `property` of a JavaScript one.
fn key_node(member: Node<'_>) -> Option<Node<'_>> {
    member
        .child_by_field_name(sx::FIELD_NAME)
        .or_else(|| member.child_by_field_name(sx::FIELD_PROPERTY))
}

/// `_member_key`: `size`, `'size'` and `['size']` all declare `size`; any
/// other computed name declares none this can read.
fn property_name(member: Node<'_>, source: &[u8]) -> Option<String> {
    let mut key = key_node(member)?;
    if key.kind() == sx::COMPUTED_PROPERTY_NAME {
        key = key
            .named_child(0)
            .filter(|inner| inner.kind() == sx::STRING)?;
    }
    if key.kind() != sx::STRING {
        return Some(text(key, source));
    }
    named_children(key)
        .into_iter()
        .map(|part| (part.kind() == sx::STRING_FRAGMENT).then(|| text(part, source)))
        .collect()
}

impl Sides {
    /// These with a member's.
    fn note(&mut self, is_static: bool) {
        self.instance |= !is_static;
        self.is_static |= is_static;
    }
}

impl<'c, 't> Typer<'c, 't> {
    /// The members of the class of the name; None when it names no class
    /// body this can read.
    fn class_members(self, class_qn: &str) -> Option<Arc<ClassMembers>> {
        remembered(&self.view.class_members, class_qn.to_owned(), || {
            Some(self.read_members(class_qn).map(Arc::new))
        })
        .flatten()
    }

    /// The body of the class of the name, and the reading of its file.
    pub fn class_body(self, class_qn: &str) -> Option<(Typer<'c, 't>, Node<'t>)> {
        let (module_qn, path) = self.view.path_below(class_qn)?;
        let there = self.in_module(module_qn)?;
        let body = class_body_at(there.file.root, &path, there.source())?;
        Some((there, body))
    }

    fn read_members(self, class_qn: &str) -> Option<ClassMembers> {
        let (there, body) = self.class_body(class_qn)?;
        let mut members = ClassMembers::default();
        let mut settled: HashSet<String> = HashSet::new();
        for member in named_children(body) {
            there.note_member(member, &mut members, &mut settled);
        }
        Some(members)
    }

    /// `settled` are the statics a member that is no overload signature has
    /// decided.
    fn note_member(
        self,
        member: Node<'t>,
        members: &mut ClassMembers,
        settled: &mut HashSet<String>,
    ) {
        let source = self.source();
        let is_static = is_static_member(member);
        if let Some(name) = property_name(member, source) {
            let is_type_only = children(member)
                .iter()
                .any(|child| child.kind() == sx::DECLARE);
            if !is_type_only {
                let sides = members.sides.entry(name.clone()).or_default();
                sides.note(is_static);
            }
            members.declared.entry(name).or_default().note(is_static);
        }
        let Some(name) = key_node(member).map(|key| text(key, source)) else {
            return;
        };
        if name == CONSTRUCTOR {
            self.note_kept(member, &mut members.kept);
        }
        if !is_static || settled.contains(&name) {
            return;
        }
        let line = self.static_line(member, &name);
        if member.kind() != sx::METHOD_SIGNATURE {
            settled.insert(name.clone());
        }
        members.statics.insert(name, line);
    }

    /// The line of a static member's body: a plain method's, or that of a
    /// field that holds a function.
    fn static_line(self, member: Node<'t>, name: &str) -> Option<usize> {
        let line = |node: Node<'t>| node.start_position().row + 1;
        let is_accessor = children(member)
            .iter()
            .any(|child| kind_in(*child, &[sx::GET, sx::SET]));
        if member.kind() == sx::METHOD_DEFINITION && !is_accessor {
            return Some(line(member));
        }
        member
            .child_by_field_name(sx::FIELD_VALUE)
            .filter(|value| {
                arrow_binding_name(*value, self.source(), self.file.ancestry()).as_deref()
                    == Some(name)
            })
            .map(line)
    }

    /// The members a constructor stores with `this.m = this.constructor.m`.
    fn note_kept(self, constructor: Node<'t>, kept: &mut HashSet<String>) {
        let source = self.source();
        let Some(block) = constructor.child_by_field_name(sx::FIELD_BODY) else {
            return;
        };
        let writes = named_children(block)
            .into_iter()
            .filter(|statement| statement.kind() == sx::EXPRESSION_STATEMENT)
            .flat_map(named_children)
            .filter(|write| write.kind() == sx::ASSIGNMENT_EXPRESSION);
        for write in writes {
            let left = field_text(write, sx::FIELD_LEFT, source);
            let right = field_text(write, sx::FIELD_RIGHT, source);
            let (Some(left), Some(right)) = (left, right) else {
                continue;
            };
            if let Some(name) = left.strip_prefix(THIS_PREFIX) {
                if right == format!("{THIS_PREFIX}{CONSTRUCTOR}{DOT}{name}") {
                    kept.insert(name.to_owned());
                }
            }
        }
    }

    /// `js_member_sides` as the class runs.
    fn sides(self, class_qn: &str, member: &str) -> Option<Sides> {
        let members = self.class_members(class_qn)?;
        Some(members.sides.get(member).copied().unwrap_or_default())
    }

    /// `js_member_sides`: the same as TypeScript reads the class; None when
    /// the name is no class's whose body this can read.
    pub fn declared_sides(self, class_qn: &str, member: &str) -> Option<Sides> {
        let members = self.class_members(class_qn)?;
        Some(members.declared.get(member).copied().unwrap_or_default())
    }

    /// `member_sides` of a class's body.
    pub fn sides_in(self, body: Node<'t>, name: &str) -> Sides {
        let mut sides = Sides::default();
        for member in named_children(body) {
            if property_name(member, self.source()).as_deref() == Some(name) {
                sides.note(is_static_member(member));
            }
        }
        sides
    }

    /// `_js_needs_instance_lookup`: whether the class's member of the name is
    /// its static one alone, which no instance has.
    pub fn needs_instance_lookup(self, class_qn: &str, member: &str) -> bool {
        let only_static = Sides {
            instance: false,
            is_static: true,
        };
        self.view.marks_of(&member_of(class_qn, member)).is_static
            || self.sides(class_qn, member) == Some(only_static)
    }

    /// `_js_instance_member`: the member an instance of the class runs, of
    /// the nearest class along its chain that declares the name for its
    /// instances. A static member hides nothing; an instance's field hides
    /// every base's method and names none to call.
    pub fn instance_member(self, class_qn: &str, member: &str) -> Option<String> {
        let mut waiting: VecDeque<&str> = VecDeque::from([class_qn]);
        let mut seen: HashSet<&str> = HashSet::from([class_qn]);
        while let Some(owner) = waiting.pop_front() {
            let owner = self.reexported(owner, false)?;
            let natural = member_of(&owner, member);
            let is_registered = self.view.is_registered(&natural);
            let is_declared = match self.sides(&owner, member) {
                Some(sides) => sides.instance || (is_registered && !sides.is_static),
                None => is_registered,
            };
            if is_declared {
                return if is_registered {
                    self.instance_variant(&natural)
                } else {
                    None
                };
            }
            for base in self.view.parents(&owner) {
                if seen.insert(base) {
                    waiting.push_back(base);
                }
            }
        }
        None
    }

    /// `_js_instance_variant`.
    fn instance_variant(self, natural: &str) -> Option<String> {
        self.view
            .variants(natural)
            .into_iter()
            .find(|(_, marks)| !marks.is_static)
            .map(|(name, _)| name.to_owned())
    }

    /// `_js_chained_instance_target`: what an instance runs of a member a
    /// chain reached.
    pub fn chained_instance_target(self, class_qn: &str, member_qn: String) -> Option<String> {
        if self.view.marks_of(&member_qn).is_static {
            return self.instance_member(class_qn, last_part(&member_qn));
        }
        Some(member_qn)
    }

    /// `_js_static_member`: the static member of the name the class object
    /// reaches, its own else the nearest ancestor's, and the line of its
    /// body. A static field or accessor of the name hides every parent's.
    pub fn static_member(self, class_qn: &str, member: &str) -> Option<(String, usize)> {
        for owner in self.view.lineage(class_qn) {
            let declared = self
                .class_members(owner)
                .and_then(|members| members.statics.get(member).copied());
            if let Some(line) = declared {
                return line.map(|line| (member_of(owner, member), line));
            }
        }
        None
    }

    /// `_js_static_member_target`: the definition that static member is,
    /// among those that share its name.
    pub fn static_member_target(self, class_qn: &str, member: &str) -> Option<String> {
        let (natural, line) = self.static_member(class_qn, member)?;
        let variants = self.view.variants(&natural);
        let mut statics = variants.iter().filter(|(_, marks)| marks.is_static);
        if let (Some((only, _)), None) = (statics.next(), statics.next()) {
            return Some((*only).to_owned());
        }
        let lines: Vec<(usize, &str)> = variants
            .iter()
            .filter_map(|(name, _)| Some((marked_line(name)?, *name)))
            .collect();
        if let Some((_, name)) = lines.iter().rev().find(|(marked, _)| *marked == line) {
            return Some((*name).to_owned());
        }
        let is_first =
            self.view.is_registered(&natural) && lines.iter().all(|(marked, _)| *marked > line);
        is_first.then_some(natural)
    }

    /// `js_is_static_member`: whether a member's name is a static one's. A
    /// field that holds an arrow is registered without its `static`, so the
    /// class's body answers for it.
    pub fn is_static_member_named(self, member_qn: &str) -> bool {
        if self.view.marks_of(member_qn).is_static {
            return true;
        }
        natural_qn(member_qn)
            .rsplit_once(DOT)
            .and_then(|(owner, member)| self.static_member_target(owner, member))
            .is_some_and(|target| target == member_qn)
    }

    /// `_js_keeps_static`: whether the class or one above stores its static
    /// member on the instance.
    pub fn keeps_static(self, class_qn: &str, member: &str) -> bool {
        self.view.lineage(class_qn).into_iter().any(|owner| {
            self.class_members(owner)
                .is_some_and(|members| members.kept.contains(member))
        })
    }

    /// `js_prototype_members`: whether the module of a constructor function
    /// gives its prototype the member.
    pub fn is_prototype_member(self, constructor_qn: &str, member: &str) -> bool {
        self.of_prototype(constructor_qn, |names| names.contains(member))
    }

    /// `_js_has_prototype_members`: whether the function constructs: its
    /// module gives its prototype a member, or it inherits.
    pub fn is_constructor(self, function_qn: &str) -> bool {
        !self.view.parents(function_qn).is_empty() || self.of_prototype(function_qn, |_| true)
    }

    /// What `read` says of the members the module gives the function's
    /// prototype, false when it gives none.
    fn of_prototype(
        self,
        constructor_qn: &str,
        read: impl FnOnce(&HashSet<String>) -> bool,
    ) -> bool {
        let Some((module_qn, _)) = self.view.path_below(constructor_qn) else {
            return false;
        };
        let members = remembered(&self.view.prototypes, module_qn.to_owned(), || {
            let there = self.in_module(module_qn);
            Some(Arc::new(
                there
                    .map(|there| there.prototype_members())
                    .unwrap_or_default(),
            ))
        });
        members.is_some_and(|members| {
            members
                .get(last_part(natural_qn(constructor_qn)))
                .is_some_and(read)
        })
    }

    /// `prototype_members`.
    fn prototype_members(self) -> PrototypeMembers {
        let (source, ancestry) = (self.source(), self.file.ancestry());
        let prototypes = Prototypes::default();
        let mut members = PrototypeMembers::new();
        for node in preorder(self.file.root) {
            let given = match prototypes.literal_member(node, source, ancestry) {
                Some(member) => Some((member.owner, member.key)),
                None if node.kind() == sx::ASSIGNMENT_EXPRESSION => assigned_member(node, source),
                None => None,
            };
            if let Some((owner, member)) = given {
                members.entry(owner).or_default().insert(member);
            }
        }
        members
    }

    /// `_js_this_binds_to_enclosing_class`: whether `this` at a node is of
    /// the class around it, not a function's or an object's method's own.
    pub fn this_is_of_class(self, node: Node<'t>) -> bool {
        let mut current = self.file.parent(node);
        while let Some(here) = current {
            let parent = self.file.parent(here);
            if here.kind() == sx::METHOD_DEFINITION {
                return parent.is_some_and(|parent| parent.kind() == sx::CLASS_BODY);
            }
            if kind_in(here, &JAVASCRIPT_CLASSES) {
                return true;
            }
            if kind_in(here, &REBINDING) {
                return false;
            }
            current = parent;
        }
        false
    }

    /// `this_names_class_at`: what `this` written at a byte is: the class
    /// itself, an instance, or neither. An arrow reads `this` from where it
    /// is written.
    pub fn this_names_class(self, point: usize) -> Option<bool> {
        let read = self.file.root.named_descendant_for_byte_range(point, point);
        self.side_around(read, |node| kind_in(node, &REBINDING))
    }

    /// `_js_ts_this_static_side`: the same of a node, whose own class ends
    /// the search.
    pub fn this_side(self, node: Node<'t>) -> Option<bool> {
        self.side_around(self.file.parent(node), |node| {
            kind_in(node, &REBINDING) || kind_in(node, &JAVASCRIPT_CLASSES)
        })
    }

    /// Whether the class member out from a node is static; None where
    /// another `this` begins before one, as `ends` says, or in an object
    /// literal's method, which reads the object.
    fn side_around(self, from: Option<Node<'t>>, ends: impl Fn(Node<'t>) -> bool) -> Option<bool> {
        let mut current = from;
        while let Some(node) = current {
            let parent = self.file.parent(node);
            if node.kind() == sx::CLASS_STATIC_BLOCK {
                return Some(true);
            }
            if node.kind() == sx::METHOD_DEFINITION || kind_in(node, &FIELDS) {
                return parent
                    .is_some_and(|parent| parent.kind() == sx::CLASS_BODY)
                    .then(|| is_static_member(node));
            }
            if ends(node) {
                return None;
            }
            current = parent;
        }
        None
    }

    /// `_js_ts_is_static_context`: whether a node is in a static member of
    /// a class, an object literal's methods between them passed over.
    pub fn is_in_static_member(self, node: Node<'t>) -> bool {
        let mut current = self.file.parent(node);
        while let Some(here) = current {
            if here.kind() == sx::CLASS_STATIC_BLOCK {
                return true;
            }
            let parent = self.file.parent(here);
            let is_member = here.kind() == sx::METHOD_DEFINITION || kind_in(here, &FIELDS);
            if is_member && parent.is_some_and(|parent| parent.kind() == sx::CLASS_BODY) {
                return is_static_member(here);
            }
            if kind_in(here, &JAVASCRIPT_CLASSES) || kind_in(here, &REBINDING) {
                return false;
            }
            current = parent;
        }
        false
    }

    /// `_js_this_is_class_instance`: whether no function between a node and
    /// the method or class around it has a `this` of its own.
    pub fn this_is_of_member(self, node: Node<'t>) -> bool {
        let mut current = self.file.parent(node);
        while let Some(here) = current {
            if here.kind() == sx::METHOD_DEFINITION || kind_in(here, &JAVASCRIPT_CLASSES) {
                return true;
            }
            if kind_in(here, &REBINDING) {
                return false;
            }
            current = self.file.parent(here);
        }
        false
    }

    /// `in_literal_arrow`: whether the `this` at a byte is read by an arrow
    /// a prototype literal holds: the scope around the literal's, not the
    /// instance.
    pub fn in_literal_arrow(self, point: usize) -> bool {
        let prototypes = Prototypes::default();
        let callable = |node: Option<Node<'t>>| {
            let mut current = node;
            while let Some(here) = current.filter(|here| !kind_in(*here, &CALLABLES)) {
                current = self.file.parent(here);
            }
            current
        };
        let mut current = callable(self.file.root.named_descendant_for_byte_range(point, point));
        while let Some(arrow) = current.filter(|node| node.kind() == sx::ARROW_FUNCTION) {
            let is_member = prototypes
                .literal_member(arrow, self.source(), self.file.ancestry())
                .is_some();
            if is_member {
                return true;
            }
            current = callable(self.file.parent(arrow));
        }
        false
    }

    /// `construction_at`: the `new` whose text starts at a byte, under any
    /// parentheses; a receiver that may evaluate to something else is none.
    pub fn construction_at(self, start: usize, written: &str) -> Option<Node<'t>> {
        let written = written.trim_end();
        let opened = written.trim_start_matches(['(', ' ', '\t', '\r', '\n']);
        if !opened.starts_with(NEW) {
            return None;
        }
        let end = start + written.len();
        let node = self
            .file
            .root
            .named_descendant_for_byte_range(start, end)
            .filter(|node| node.start_byte() == start && node.end_byte() == end)?;
        receiver_operand(Some(node)).filter(|node| node.kind() == sx::NEW_EXPRESSION)
    }
}

/// `marker_line`: the line a duplicate's name carries.
fn marked_line(name: &str) -> Option<usize> {
    let marker = name
        .strip_prefix(natural_qn(name))?
        .strip_prefix(DUP_MARKER)?;
    marker.split('_').next()?.parse().ok()
}
