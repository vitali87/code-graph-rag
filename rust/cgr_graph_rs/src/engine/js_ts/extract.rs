//! Stage 4 for one JS/TS file (docs/reports/PHASE4_JSTS.md, section 3):
//! what pass 2 registers from it up to its module extras, read off its tree
//! as the definition processor reads it.
//!
//! Python finds a file's definitions with a query, which matches a node of
//! the listed kinds anywhere in the tree, inside one the parser recovered
//! from an error too, and sorts the matches by start and end byte. The
//! function query captures every function declaration, generator, function
//! expression, arrow and method definition, and for TypeScript and TSX
//! every function signature, an interface's method signatures and a class
//! body's abstract ones; the class query every class declaration and
//! expression, and for TypeScript and TSX every abstract class, enum,
//! interface, type alias and namespace (`internal_module`). The walk here
//! visits every node the same way, with a stack of its own, so no nesting
//! can overflow a worker's. Pass 2 then registers, file by file:
//!
//! - TypeScript's overloads folded (`folded_overload_signatures`): a
//!   signature beside its implementation, or after another of its own, is
//!   no definition;
//! - the functions (`_ingest_all_functions`): each capture but a class's
//!   member, named by the FQN walk when its own node names it
//!   (`_try_unified_fqn_resolution`: a function declaration, a method
//!   definition), else by its `name` field or the binding it is the value of
//!   under the functions and classes around it
//!   (`_resolve_generic_function`). A capture with no name at all is held
//!   back to the end of the file, where only those no later pass names
//!   register; that flush, like the later passes, is the next slice's;
//! - the classes (`_process_class_node`), each followed by its members
//!   (`_ingest_class_methods`): the captures inside its body with no class
//!   or bodied function between, an overloaded interface or abstract
//!   member's first signature only.
//!
//! Every name goes through the registry as `register_unique_qn` hands it
//! out (`Names`): the first takes the plain name, a later one `@line`, then
//! `@line_column`, and a type and a value of one name keep it both
//! (TypeScript's declaration spaces). Read on the pool, a file sees only
//! its own names, and records every name it asked about; the fold
//! (`fold`) keeps that read when none of those names was taken before the
//! file in walk order, and otherwise reads the file again over the
//! project's registry as the walk left it, as pass 2 sees it.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};

use tree_sitter::Node;

use super::ancestry::Ancestry;
use super::callables::invoked_parameters;
use super::exports::Exports;
use super::extras::{self, Extras};
use super::facts::{self, Groups, Member, Members, Owner, Pending};
use super::parents;
use super::props::{
    self, overloads, Reader, IS_BODY_SCOPED_NAME, IS_OBJECT_MEMBER, OBJECT_BINDING,
};
use super::prototypes::Prototypes;
use super::syntax as sx;
use super::{docs, Grammar, WalkRules};
use crate::engine::cut_names::CutNames;
use crate::engine::go::extract::{children, named_children, text};
use crate::engine::go::props::{NodeRow, Properties, Value, MODULE};
use crate::engine::merge::{Label, Registry};
use crate::trees::interface::interface_fingerprint;

/// Between a qualified name's parts (`cs.SEPARATOR_DOT`).
const DOT: &str = ".";
/// What a prototype member's assignment target spells
/// (`cs.SEPARATOR_PROTOTYPE`).
pub(super) const PROTOTYPE: &str = ".prototype.";
/// Before a variant's line (`cs.DUP_QN_MARKER`) and its column
/// (`cs.DUP_QN_COLUMN_MARKER`).
const DUP_MARKER: &str = "@";
const COLUMN_MARKER: &str = "_";
/// The name Python gives a class expression with no binding
/// (`cs.PREFIX_ANONYMOUS`).
const ANONYMOUS: &str = "anonymous_";
/// What brackets a computed member name (`cs.JS_COMPUTED_NAME_PREFIX`,
/// `cs.JS_COMPUTED_NAME_SUFFIX`), which keeps its dots.
const COMPUTED_OPEN: char = '[';
const COMPUTED_CLOSE: char = ']';
/// What an invoked function's position name opens with
/// (`cs.PREFIX_IIFE`, `cs.PREFIX_ARROW`, `cs.PREFIX_FUNC` and
/// `cs.PREFIX_IIFE_DIRECT`).
const IIFE: &str = "iife_";
const IIFE_ARROW: &str = "arrow";
const IIFE_FUNCTION: &str = "func";
const IIFE_DIRECT: &str = "iife_direct_";
/// The name of a default export's value (`cs.JS_DEFAULT_EXPORT_NAME`).
const DEFAULT_EXPORT: &str = "default";

/// The function query's node kinds (`JS_TS_FUNCTION_NODES`).
const FUNCTIONS: [&str; 6] = [
    sx::FUNCTION_DECLARATION,
    sx::GENERATOR_FUNCTION_DECLARATION,
    sx::GENERATOR_FUNCTION,
    sx::FUNCTION_EXPRESSION,
    sx::ARROW_FUNCTION,
    sx::METHOD_DEFINITION,
];
/// The specs' function node types: the query's, and TypeScript's
/// signatures, which only its grammars hold (`_TS_FUNCTION_NODE_TYPES`).
pub(super) const FUNCTION_TYPES: [&str; 7] = [
    sx::FUNCTION_DECLARATION,
    sx::GENERATOR_FUNCTION_DECLARATION,
    sx::GENERATOR_FUNCTION,
    sx::FUNCTION_EXPRESSION,
    sx::ARROW_FUNCTION,
    sx::METHOD_DEFINITION,
    sx::FUNCTION_SIGNATURE,
];
/// The specs' class node types (`JS_TS_CLASS_NODES`, and
/// `_TS_CLASS_NODE_TYPES`'s, which only TypeScript's grammars hold).
pub(super) const CLASSES: [&str; 7] = [
    sx::CLASS_DECLARATION,
    sx::CLASS,
    sx::ABSTRACT_CLASS_DECLARATION,
    sx::ENUM_DECLARATION,
    sx::INTERFACE_DECLARATION,
    sx::TYPE_ALIAS_DECLARATION,
    sx::INTERNAL_MODULE,
];
/// The nodes the FQN walk takes a name from (`FQN_JS_SCOPE_TYPES`,
/// `FQN_TS_SCOPE_TYPES`), of which `_js_scope_name` names these alone.
const NAMED_SCOPES: [&str; 8] = [
    sx::CLASS_DECLARATION,
    sx::CLASS,
    sx::FUNCTION_DECLARATION,
    sx::FUNCTION_EXPRESSION,
    sx::GENERATOR_FUNCTION,
    sx::ARROW_FUNCTION,
    sx::METHOD_DEFINITION,
    sx::INTERNAL_MODULE,
];
/// The members repeated per overload (`TS_BODILESS_METHOD_TYPES`).
const BODILESS_MEMBERS: [&str; 3] = [
    sx::METHOD_SIGNATURE,
    sx::ABSTRACT_METHOD_SIGNATURE,
    sx::PROPERTY_SIGNATURE,
];
/// Wrappers a value is bound through (`_BINDING_WRAPPER_TYPES`).
const BINDING_WRAPPERS: [&str; 4] = [
    sx::PARENTHESIZED_EXPRESSION,
    sx::AS_EXPRESSION,
    sx::SATISFIES_EXPRESSION,
    sx::NON_NULL_EXPRESSION,
];
/// Wrappers an object literal sits in (`_OBJECT_LITERAL_WRAPPERS`).
pub(super) const OBJECT_WRAPPERS: [&str; 3] = [
    sx::AS_EXPRESSION,
    sx::SATISFIES_EXPRESSION,
    sx::PARENTHESIZED_EXPRESSION,
];

pub(super) fn kind_in(node: Node<'_>, kinds: &[&str]) -> bool {
    kinds.contains(&node.kind())
}

pub(super) fn same(a: Node<'_>, b: Node<'_>) -> bool {
    a.id() == b.id()
}

/// Whether `child` is the node `parent`'s `field` holds.
pub(super) fn holds(parent: Node<'_>, field: &str, child: Node<'_>) -> bool {
    parent
        .child_by_field_name(field)
        .is_some_and(|held| same(held, child))
}

/// `safe_decode_text(node)`: the node's text, empty when it spans nothing.
fn decoded(node: Option<Node<'_>>, source: &[u8]) -> Option<String> {
    node.map(|node| text(node, source))
}

/// The `name` field's text when it has any (`name_node and name_node.text`).
pub(super) fn own_name(node: Node<'_>, source: &[u8]) -> Option<String> {
    decoded(node.child_by_field_name(sx::FIELD_NAME), source).filter(|name| !name.is_empty())
}

/// What a definition registers as: `NodeType`'s values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Kind {
    Function,
    Method,
    Class,
    Interface,
    Enum,
    Type,
}

impl Kind {
    /// The fold registry's label for it.
    pub fn registry_label(self) -> Label {
        match self {
            Kind::Function => Label::Function,
            Kind::Method => Label::Method,
            Kind::Class => Label::Class,
            Kind::Interface => Label::Interface,
            Kind::Enum => Label::Enum,
            Kind::Type => Label::Type,
        }
    }

    /// The kind a registry label stands for.
    fn of_label(label: Label) -> Kind {
        match label {
            Label::Function => Kind::Function,
            Label::Method => Kind::Method,
            Label::Class => Kind::Class,
            Label::Interface => Kind::Interface,
            Label::Enum => Kind::Enum,
            Label::Type => Kind::Type,
        }
    }

    /// The node label it is written as (`NodeType`'s value).
    pub fn label(self) -> &'static str {
        match self {
            Kind::Function => "Function",
            Kind::Method => "Method",
            Kind::Class => "Class",
            Kind::Interface => "Interface",
            Kind::Enum => "Enum",
            Kind::Type => "Type",
        }
    }

    /// Whether it lives in TypeScript's type declaration space
    /// (`TYPE_SPACE_KINDS`).
    fn is_type_space(self) -> bool {
        matches!(self, Kind::Interface | Kind::Type)
    }

    /// `determine_node_type` for a class capture.
    fn of_class(node: Node<'_>) -> Kind {
        match node.kind() {
            sx::INTERFACE_DECLARATION => Kind::Interface,
            sx::ENUM_DECLARATION => Kind::Enum,
            sx::TYPE_ALIAS_DECLARATION => Kind::Type,
            _ => Kind::Class,
        }
    }
}

/// One registration a file made, in order: the name it asked for, the one
/// it took, what it registered as, whether TypeScript's declaration spaces
/// counted (`register_unique_qn`'s `kind`), and where it starts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Registration {
    pub natural: String,
    pub qualified_name: String,
    pub kind: Kind,
    pub typed: bool,
    pub line: usize,
    pub column: usize,
}

/// The registry as one file's registrations see it, as the function
/// registry hands names out (`register_unique_qn`) and records them
/// (`insert`): the file's own registrations over `base`, the project's
/// registry as the walk left it before the file, when the fold gives it.
/// Without it, every name the file asks about is kept (`read`,
/// `line_claims`), so the fold can tell whether the project held any.
#[derive(Default)]
pub struct Names<'g> {
    base: Option<&'g Registry>,
    entries: HashMap<String, Kind>,
    /// A name a type and a value both hold, by the type's kind
    /// (`_type_twins`).
    twins: HashMap<String, Kind>,
    /// `natural@line` -> the column that first claimed that line.
    variant_columns: HashMap<String, usize>,
    /// The file's registrations, in order.
    pub registrations: Vec<Registration>,
    /// Every name the file asked about (behind a cell: a lookup is a read),
    /// and every `natural@line` it claimed.
    read: RefCell<Vec<String>>,
    line_claims: Vec<String>,
}

impl<'g> Names<'g> {
    /// The registrations of a file read over `base`.
    pub fn over(base: &'g Registry) -> Self {
        Names {
            base: Some(base),
            ..Names::default()
        }
    }

    /// `register_unique_qn(natural, line, column, kind)` then
    /// `registry[name] = kind`: the name the definition takes.
    pub fn register(&mut self, natural: &str, line: usize, column: usize, kind: Kind) -> String {
        self.registered(natural, line, column, kind, true)
    }

    /// `register_unique_qn(natural, line, column)` with no kind, as the
    /// module extras call it but for assignment arrows, then
    /// `registry[name] = FUNCTION`: a type of the name does not let it keep
    /// the plain one.
    pub fn register_function(&mut self, natural: &str, line: usize, column: usize) -> String {
        self.registered(natural, line, column, Kind::Function, false)
    }

    fn registered(
        &mut self,
        natural: &str,
        line: usize,
        column: usize,
        kind: Kind,
        typed: bool,
    ) -> String {
        let name = self.unique(natural, line, column, typed.then_some(kind));
        self.insert(&name, kind);
        self.registrations.push(Registration {
            natural: natural.to_owned(),
            qualified_name: name.clone(),
            kind,
            typed,
            line,
            column,
        });
        name
    }

    /// The names the file asked about and the lines it claimed, for the
    /// fold's check.
    pub fn into_reads(self) -> (Vec<String>, Vec<String>) {
        (self.read.into_inner(), self.line_claims)
    }

    /// `name in function_registry`.
    pub fn contains(&self, name: &str) -> bool {
        self.note(name);
        self.taken(name)
    }

    /// Whether a type and a value both hold `name`, so that the type space
    /// reads another kind than the registry's entry (`type_kind(qn) !=
    /// get(qn)`).
    pub fn is_twin(&self, name: &str) -> bool {
        self.note(name);
        self.twin(name)
            .is_some_and(|twin| self.entry(name) != Some(twin))
    }

    /// `_method_container_label`: the kind a member's DEFINES_METHOD starts
    /// from, its container declared as `declared`. The declared kind where
    /// the type space reads it so, as a TypeScript interface beside a value
    /// of its name keeps its members; else the registered kind, unless a
    /// method holds the name.
    pub fn container_kind(&self, container: &str, declared: Kind) -> Kind {
        self.note(container);
        let type_side = self.twin(container).or_else(|| self.entry(container));
        if type_side == Some(declared) {
            return declared;
        }
        match self.entry(container) {
            Some(kind) if kind != Kind::Method => kind,
            _ => declared,
        }
    }

    fn note(&self, name: &str) {
        if self.base.is_none() {
            self.read.borrow_mut().push(name.to_owned());
        }
    }

    fn taken(&self, name: &str) -> bool {
        self.entries.contains_key(name) || self.base.is_some_and(|base| base.contains(name))
    }

    fn entry(&self, name: &str) -> Option<Kind> {
        self.entries.get(name).copied().or_else(|| {
            self.base
                .and_then(|base| base.entry(name))
                .map(Kind::of_label)
        })
    }

    fn twin(&self, name: &str) -> Option<Kind> {
        self.twins.get(name).copied().or_else(|| {
            self.base
                .and_then(|base| base.twin(name))
                .map(Kind::of_label)
        })
    }

    fn unique(&mut self, natural: &str, line: usize, column: usize, kind: Option<Kind>) -> String {
        self.note(natural);
        if !self.taken(natural) || kind.is_some_and(|kind| self.claim_other_space(natural, kind)) {
            return natural.to_owned();
        }
        let variant = format!("{natural}{DUP_MARKER}{line}");
        if self.base.is_none() {
            self.line_claims.push(variant.clone());
        }
        let base = self.base;
        let claimed = *self
            .variant_columns
            .entry(variant.clone())
            .or_insert_with_key(|key| base.and_then(|base| base.line_claim(key)).unwrap_or(column));
        if claimed == column {
            variant
        } else {
            format!("{variant}{COLUMN_MARKER}{column}")
        }
    }

    /// `claim_other_space`: a type sharing a value's name, or a value a
    /// type's, keeps it.
    fn claim_other_space(&mut self, natural: &str, kind: Kind) -> bool {
        let Some(held) = self.entry(natural) else {
            return false;
        };
        if self.twin(natural).is_some() || kind.is_type_space() == held.is_type_space() {
            return false;
        }
        let twin = if kind.is_type_space() { kind } else { held };
        self.twins.insert(natural.to_owned(), twin);
        true
    }

    /// `insert`: the value keeps the entry a type twin registers under.
    fn insert(&mut self, name: &str, kind: Kind) {
        if let Some(held) = self.entry(name) {
            if held != kind && self.twin(name) == Some(kind) {
                return;
            }
        }
        self.entries.insert(name.to_owned(), kind);
    }
}

/// The function and class captures, each sorted by start and end byte as
/// `sorted_captures` sorts them.
pub struct Captures<'t> {
    pub functions: Vec<Node<'t>>,
    pub classes: Vec<Node<'t>>,
}

impl<'t> Captures<'t> {
    pub fn of(root: Node<'t>, grammar: Grammar) -> Self {
        let mut functions = Vec::new();
        let mut classes = Vec::new();
        let mut pending = vec![root];
        while let Some(node) = pending.pop() {
            if node.is_named() {
                if is_function_capture(node, grammar) {
                    functions.push(node);
                }
                if kind_in(node, &CLASSES) {
                    classes.push(node);
                }
            }
            let mut found = children(node);
            found.reverse();
            pending.extend(found);
        }
        functions.sort_by_key(|node| (node.start_byte(), node.end_byte()));
        classes.sort_by_key(|node| (node.start_byte(), node.end_byte()));
        Captures { functions, classes }
    }
}

/// Whether the function query captures `node` (`_TS_FUNCTION_QUERY` for
/// TypeScript and TSX: a member signature only where it is one).
fn is_function_capture(node: Node<'_>, grammar: Grammar) -> bool {
    if kind_in(node, &FUNCTIONS) {
        return true;
    }
    if !grammar.is_typescript() {
        return false;
    }
    // Tree-sitter finds a node's parent from the root, so only where it says.
    let is_in = |kind: &str| node.parent().is_some_and(|parent| parent.kind() == kind);
    match node.kind() {
        sx::FUNCTION_SIGNATURE => true,
        sx::METHOD_SIGNATURE => is_in(sx::INTERFACE_BODY),
        sx::ABSTRACT_METHOD_SIGNATURE => is_in(sx::CLASS_BODY),
        _ => false,
    }
}

/// A function type that holds a body, where a member's class stops
/// reaching it.
fn is_bodied_function(node: Node<'_>) -> bool {
    kind_in(node, &FUNCTION_TYPES) && node.child_by_field_name(sx::FIELD_BODY).is_some()
}

/// `is_method_node`: a class comes before the module or a bodied function
/// on the way up.
fn is_method_node<'t>(node: Node<'t>, ancestry: &Ancestry<'t>) -> bool {
    let mut current = ancestry.parent(node);
    while let Some(here) = current {
        if here.kind() == sx::PROGRAM {
            return false;
        }
        if kind_in(here, &CLASSES) {
            return true;
        }
        if is_bodied_function(here) {
            return false;
        }
        current = ancestry.parent(here);
    }
    false
}

/// `_method_belongs_directly`: no class or bodied function between a
/// member and its class.
fn belongs_directly(member: Node<'_>, class: Node<'_>) -> bool {
    let mut current = member.parent();
    while let Some(here) = current {
        if same(here, class) {
            return true;
        }
        if kind_in(here, &CLASSES) || is_bodied_function(here) {
            return false;
        }
        current = here.parent();
    }
    false
}

/// `_is_in_function`: whether `node` is in a function that has a body.
fn is_in_function<'t>(node: Node<'t>, ancestry: &Ancestry<'t>) -> bool {
    let mut current = ancestry.parent(node);
    while let Some(here) = current {
        if is_bodied_function(here) {
            return true;
        }
        current = ancestry.parent(here);
    }
    false
}

/// `_value_binding_name`: the declarator's or field's name a value is
/// bound to, through its wrappers.
fn value_binding_name<'t>(
    node: Node<'t>,
    source: &[u8],
    ancestry: &Ancestry<'t>,
) -> Option<String> {
    let mut node = node;
    let mut parent = ancestry.parent(node);
    while let Some(wrapper) = parent.filter(|parent| kind_in(*parent, &BINDING_WRAPPERS)) {
        node = wrapper;
        parent = ancestry.parent(wrapper);
    }
    held_binding_name(parent?, node, source)
}

/// The declarator's or field's name `holder` binds `value` to.
fn held_binding_name(holder: Node<'_>, value: Node<'_>, source: &[u8]) -> Option<String> {
    if !holds(holder, sx::FIELD_VALUE, value) {
        return None;
    }
    // A JavaScript class field keeps its key under `property`; a TypeScript
    // one and a declarator, under `name`.
    let field = if holder.kind() == sx::FIELD_DEFINITION {
        sx::FIELD_PROPERTY
    } else {
        sx::FIELD_NAME
    };
    let name = holder
        .child_by_field_name(field)
        .filter(|name| name.kind() == sx::IDENTIFIER || name.kind() == sx::PROPERTY_IDENTIFIER)?;
    Some(text(name, source))
}

/// `arrow_binding_name`.
pub(super) fn arrow_binding_name<'t>(
    node: Node<'t>,
    source: &[u8],
    ancestry: &Ancestry<'t>,
) -> Option<String> {
    let bound = matches!(
        node.kind(),
        sx::ARROW_FUNCTION | sx::FUNCTION_EXPRESSION | sx::GENERATOR_FUNCTION
    );
    bound
        .then(|| value_binding_name(node, source, ancestry))
        .flatten()
}

/// `_is_default_export_value`: the value of an `export default`.
fn is_default_export_value<'t>(node: Node<'t>, ancestry: &Ancestry<'t>) -> bool {
    let mut node = node;
    let mut parent = ancestry.parent(node);
    while let Some(wrapper) = parent.filter(|parent| kind_in(*parent, &BINDING_WRAPPERS)) {
        node = wrapper;
        parent = ancestry.parent(wrapper);
    }
    parent.is_some_and(|parent| {
        parent.kind() == sx::EXPORT_STATEMENT
            && holds(parent, sx::FIELD_VALUE, node)
            && children(parent)
                .iter()
                .any(|child| child.kind() == sx::DEFAULT)
    })
}

/// `class_binding_name`: a class expression's own name, its binding's, the
/// default export's, or its position's.
pub(super) fn class_binding_name<'t>(
    class: Node<'t>,
    source: &[u8],
    ancestry: &Ancestry<'t>,
) -> String {
    if let Some(name) = own_name(class, source) {
        return name;
    }
    if let Some(bound) = value_binding_name(class, source, ancestry) {
        return bound;
    }
    if is_default_export_value(class, ancestry) {
        return DEFAULT_EXPORT.to_owned();
    }
    let start = class.start_position();
    format!("{ANONYMOUS}{}_{}", start.row, start.column)
}

/// `_js_get_name`: the name the FQN walk reads off a node, empty included.
fn js_get_name<'t>(node: Node<'t>, source: &[u8], ancestry: &Ancestry<'t>) -> Option<String> {
    match node.kind() {
        sx::CLASS => Some(class_binding_name(node, source, ancestry)),
        sx::FUNCTION_DECLARATION
        | sx::CLASS_DECLARATION
        | sx::METHOD_DEFINITION
        | sx::INTERNAL_MODULE => own_name(node, source),
        _ => named_expression_binding(node, source, ancestry),
    }
}

/// `_js_scope_name`: the name a definition inside `node` is found under. A
/// function value lends the name it is bound to, else its own.
fn js_scope_name<'t>(node: Node<'t>, source: &[u8], ancestry: &Ancestry<'t>) -> Option<String> {
    match node.kind() {
        sx::ARROW_FUNCTION => arrow_binding_name(node, source, ancestry),
        sx::FUNCTION_EXPRESSION | sx::GENERATOR_FUNCTION => {
            stored_name(node, source, ancestry).or_else(|| own_name(node, source))
        }
        _ => js_get_name(node, source, ancestry),
    }
}

/// `scoped_name_parts(start, JS)`: the names of the named scopes from
/// `start` out, outermost first.
pub(super) fn scoped_name_parts<'t>(
    start: Option<Node<'t>>,
    source: &[u8],
    ancestry: &Ancestry<'t>,
) -> Vec<String> {
    let mut parts = Vec::new();
    let mut current = start;
    while let Some(here) = current {
        if kind_in(here, &NAMED_SCOPES) {
            let name = js_scope_name(here, source, ancestry);
            parts.extend(name.filter(|name| !name.is_empty()));
        }
        current = ancestry.parent(here);
    }
    parts.reverse();
    parts
}

/// `module_qn.part.part.name`.
pub(super) fn qualified(module_qn: &str, parts: &[String], name: &str) -> String {
    let mut joined = String::from(module_qn);
    for part in parts.iter().map(String::as_str).chain([name]) {
        joined.push_str(DOT);
        joined.push_str(part);
    }
    joined
}

/// A definition's natural qualified name and the name it registers under.
pub struct Identity {
    pub qualified_name: String,
    pub name: String,
}

/// `_resolve_function_identity` for a named function; None for one with no
/// name, which pass 2 holds back for its end-of-file flush.
fn function_identity<'t>(file: &File<'_, 't>, node: Node<'t>) -> Option<Identity> {
    let (source, ancestry) = (file.reader.source, &file.reader.ancestry);
    if let Some(member) = file.prototypes.literal_member(node, source, ancestry) {
        let owner = member
            .constructor
            .and_then(|constructor| constructor_qn(file, constructor))
            .unwrap_or_else(|| qualified(file.module_qn, &[], &member.owner));
        return Some(Identity {
            qualified_name: format!("{owner}{DOT}{}", member.key),
            name: member.key,
        });
    }
    if let Some(name) = js_get_name(node, source, ancestry).filter(|name| !name.is_empty()) {
        let parts = scoped_name_parts(ancestry.parent(node), source, ancestry);
        let qualified_name = qualified(file.module_qn, &parts, &name);
        let simple = if name.starts_with(COMPUTED_OPEN) && name.ends_with(COMPUTED_CLOSE) {
            name
        } else {
            qualified_name
                .rsplit(DOT)
                .next()
                .unwrap_or_default()
                .to_owned()
        };
        return Some(Identity {
            qualified_name,
            name: simple,
        });
    }
    let name = function_name(node, source, ancestry).filter(|name| !name.is_empty())?;
    let qualified_name = nested_parts(node, source, ancestry).map_or_else(
        || qualified(file.module_qn, &[], &name),
        |parts| qualified(file.module_qn, &parts, &name),
    );
    Some(Identity {
        qualified_name,
        name,
    })
}

/// `_js_constructor_qn`: the name a constructor declared in a function is
/// registered under, else the one it will be.
fn constructor_qn<'t>(file: &File<'_, 't>, constructor: Node<'t>) -> Option<String> {
    match file.locations.get(&span(constructor)) {
        Some(location) => Some(location.qualified_name.clone()),
        None => function_identity(file, constructor).map(|identity| identity.qualified_name),
    }
}

/// `_extract_function_name`: the `name` field's text, else the binding's.
fn function_name<'t>(node: Node<'t>, source: &[u8], ancestry: &Ancestry<'t>) -> Option<String> {
    own_name(node, source).or_else(|| arrow_binding_name(node, source, ancestry))
}

/// `_get_name_from_function_ancestor`.
pub(super) fn ancestor_function_name<'t>(
    node: Node<'t>,
    source: &[u8],
    ancestry: &Ancestry<'t>,
) -> Option<String> {
    stored_name(node, source, ancestry)
        .or_else(|| own_name(node, source))
        .or_else(|| function_name(node, source, ancestry))
}

/// `_is_nested_within_class_member`: a member or function between `node`
/// and its class.
fn nested_within_member<'t>(node: Node<'t>, class: Node<'t>, ancestry: &Ancestry<'t>) -> bool {
    let mut current = ancestry.parent(node);
    while let Some(here) = current.filter(|here| !same(*here, class)) {
        if here.kind() == sx::METHOD_DEFINITION || kind_in(here, &FUNCTION_TYPES) {
            return true;
        }
        current = ancestry.parent(here);
    }
    false
}

/// `_collect_ancestor_path_parts`: the names of the functions and classes
/// around a function, outermost first; None when it is a class's own member,
/// whose name is then the module's.
fn nested_parts<'t>(node: Node<'t>, source: &[u8], ancestry: &Ancestry<'t>) -> Option<Vec<String>> {
    let mut parts = Vec::new();
    let mut current = ancestry.parent(node);
    while let Some(here) = current.filter(|here| here.kind() != sx::PROGRAM) {
        let part = if kind_in(here, &FUNCTION_TYPES) {
            ancestor_function_name(here, source, ancestry)
        } else if kind_in(here, &CLASSES) {
            if !nested_within_member(node, here, ancestry) {
                return None;
            }
            own_name(here, source).or_else(|| {
                (here.kind() == sx::CLASS).then(|| class_binding_name(here, source, ancestry))
            })
        } else {
            None
        };
        parts.extend(part);
        current = ancestry.parent(here);
    }
    parts.reverse();
    Some(parts)
}

/// `resolve_class_identity`: the FQN walk's name for a class declaration,
/// class expression or namespace, else the `name` field (or the declarator
/// a class is bound by) under the classes around it.
pub(super) fn class_identity<'t>(
    node: Node<'t>,
    source: &[u8],
    module_qn: &str,
    ancestry: &Ancestry<'t>,
) -> Option<Identity> {
    if let Some(name) = js_get_name(node, source, ancestry).filter(|name| !name.is_empty()) {
        let parts = scoped_name_parts(ancestry.parent(node), source, ancestry);
        return Some(Identity {
            qualified_name: qualified(module_qn, &parts, &name),
            name,
        });
    }
    let name = class_name(node, source, ancestry)?;
    let parts = class_path(node, source, ancestry);
    Some(Identity {
        qualified_name: qualified(module_qn, &parts, &name),
        name,
    })
}

/// `extract_class_name`: the `name` field's text, else the first named
/// identifier of a declarator around the class.
fn class_name<'t>(node: Node<'t>, source: &[u8], ancestry: &Ancestry<'t>) -> Option<String> {
    if let Some(name) = own_name(node, source) {
        return Some(name);
    }
    let mut current = ancestry.parent(node);
    while let Some(here) = current {
        if here.kind() == sx::VARIABLE_DECLARATOR {
            let named = children(here)
                .into_iter()
                .filter(|child| child.kind() == sx::IDENTIFIER)
                .map(|child| text(child, source))
                .find(|name| !name.is_empty());
            if named.is_some() {
                return named;
            }
        }
        current = ancestry.parent(here);
    }
    None
}

/// `build_module_path` with the classes: the `name` field of each class
/// type around a declaration, outermost first.
pub(super) fn class_path<'t>(
    node: Node<'t>,
    source: &[u8],
    ancestry: &Ancestry<'t>,
) -> Vec<String> {
    let mut parts = Vec::new();
    let mut current = ancestry.parent(node);
    while let Some(here) = current {
        if kind_in(here, &CLASSES) {
            parts.extend(decoded(here.child_by_field_name(sx::FIELD_NAME), source));
        }
        current = ancestry.parent(here);
    }
    parts.reverse();
    parts
}

/// `_resolve_method_name` for JS/TS: the field or declarator an arrow or
/// function expression is the value of, else the `name` field's text. A
/// field the parser found no name for gives its value none.
fn member_name<'t>(node: Node<'t>, source: &[u8], ancestry: &Ancestry<'t>) -> Option<String> {
    let is_written = |name: &String| !name.is_empty();
    named_expression_binding(node, source, ancestry)
        .filter(is_written)
        .or_else(|| arrow_binding_name(node, source, ancestry).filter(is_written))
        .or_else(|| {
            node.child_by_field_name(sx::FIELD_NAME)
                .map(|name| text(name, source))
        })
}

/// How far above a definition what names it can be: an arrow's declarator or
/// field, past parentheses.
const NAME_ABOVE: usize = 3;

/// The token `name` was read off (`_name_span`): the `name` field of the
/// definition, or the name of the declarator or field that holds it.
fn name_token<'t>(
    node: Node<'t>,
    name: &str,
    source: &[u8],
    ancestry: &Ancestry<'t>,
) -> Option<Node<'t>> {
    let mut current = Some(node);
    for _ in 0..=NAME_ABOVE {
        let here = current?;
        let field = if here.kind() == sx::FIELD_DEFINITION {
            sx::FIELD_PROPERTY
        } else {
            sx::FIELD_NAME
        };
        let token = here
            .child_by_field_name(field)
            .filter(|token| source.get(token.byte_range()) == Some(name.as_bytes()));
        if token.is_some() {
            return token;
        }
        current = ancestry.parent(here);
    }
    None
}

/// `callable_property`: a property declared with a function type, an
/// optional method's included.
pub(super) fn callable_property(member: Node<'_>) -> bool {
    if member.kind() != sx::PROPERTY_SIGNATURE {
        return false;
    }
    let mut annotation = member.child_by_field_name(sx::FIELD_TYPE);
    while let Some(wrapper) =
        annotation.filter(|node| kind_in(*node, &[sx::TYPE_ANNOTATION, sx::PARENTHESIZED_TYPE]))
    {
        annotation = named_children(wrapper)
            .into_iter()
            .find(|child| child.kind() != sx::COMMENT);
    }
    annotation.is_some_and(|node| node.kind() == sx::FUNCTION_TYPE)
}

/// `named_type_methods`: the methods an interface's body, or the object
/// types an alias's value is or intersects, declare for the type itself.
fn named_type_methods(body: Node<'_>) -> Vec<Node<'_>> {
    let mut methods = Vec::new();
    let mut stack = vec![body];
    while let Some(node) = stack.pop() {
        match node.kind() {
            sx::INTERSECTION_TYPE | sx::PARENTHESIZED_TYPE => {
                stack.extend(named_children(node).into_iter().rev());
            }
            sx::OBJECT_TYPE | sx::INTERFACE_BODY => {
                methods.extend(named_children(node).into_iter().filter(|child| {
                    child.kind() == sx::METHOD_SIGNATURE || callable_property(*child)
                }));
            }
            _ => {}
        }
    }
    methods
}

/// The nodes a class may take its methods from, before those that are not
/// directly its own are left out: a named type's own signatures, else every
/// function captured in its body.
fn declared_methods<'t>(class: Node<'t>, functions: &[Node<'t>]) -> Vec<Node<'t>> {
    let (field, named_type) = match class.kind() {
        sx::TYPE_ALIAS_DECLARATION => (sx::FIELD_VALUE, true),
        sx::INTERFACE_DECLARATION => (sx::FIELD_BODY, true),
        _ => (sx::FIELD_BODY, false),
    };
    match class.child_by_field_name(field) {
        Some(body) if named_type => named_type_methods(body),
        Some(body) => body_captures(body, functions).copied().collect(),
        None => Vec::new(),
    }
}

/// `repeats_member_signature`: an overloaded interface or abstract member's
/// signature after its first.
fn repeats_member_signature(member: Node<'_>, source: &[u8], seen: &mut HashSet<String>) -> bool {
    if !kind_in(member, &BODILESS_MEMBERS) {
        return false;
    }
    let Some(name) = decoded(member.child_by_field_name(sx::FIELD_NAME), source) else {
        return false;
    };
    !seen.insert(name)
}

// --------------------------------------------------- an object's members

/// `is_object_literal_method`: a method written in an object literal, or a
/// named function stored under one of its keys.
pub(super) fn is_object_literal_method<'t>(
    node: Node<'t>,
    source: &[u8],
    ancestry: &Ancestry<'t>,
) -> bool {
    match ancestry.parent(node).map(|parent| parent.kind()) {
        Some(sx::PAIR) => named_expression_binding(node, source, ancestry).is_some(),
        Some(sx::OBJECT) => node.kind() == sx::METHOD_DEFINITION,
        _ => false,
    }
}

/// `_member_key`: the key a member of an object literal names, a quoted
/// key by what it spells.
fn member_key(member: Node<'_>, source: &[u8]) -> Option<String> {
    if member.kind() == sx::SHORTHAND_PROPERTY_IDENTIFIER {
        return Some(text(member, source));
    }
    let field = if member.kind() == sx::PAIR {
        sx::FIELD_KEY
    } else {
        sx::FIELD_NAME
    };
    let key = member.child_by_field_name(field)?;
    let key = if key.kind() == sx::STRING {
        named_children(key)
            .into_iter()
            .find(|child| child.kind() == sx::STRING_FRAGMENT)
            .unwrap_or(key)
    } else {
        key
    };
    Some(text(key, source))
}

/// `_computed_key`.
fn computed_key(member: Node<'_>) -> bool {
    let field = if member.kind() == sx::PAIR {
        sx::FIELD_KEY
    } else {
        sx::FIELD_NAME
    };
    member
        .child_by_field_name(field)
        .is_some_and(|key| key.kind() == sx::COMPUTED_PROPERTY_NAME)
}

/// `_overridden_later` for every member of `object` at once: the ids of
/// those a later spread, same key or computed key may replace the value
/// of. Read from the last member back, so the object is walked once
/// rather than once per member, which a literal of many members would pay
/// the square of.
fn overridden_members(object: Node<'_>, source: &[u8]) -> HashSet<usize> {
    let mut overridden = HashSet::new();
    let mut later_keys = HashSet::new();
    let mut later_wildcard = false;
    for child in named_children(object).into_iter().rev() {
        let key = member_key(child, source);
        if later_wildcard || key.as_ref().is_some_and(|key| later_keys.contains(key)) {
            overridden.insert(child.id());
        }
        later_wildcard |= child.kind() == sx::SPREAD_ELEMENT || computed_key(child);
        later_keys.extend(key);
    }
    overridden
}

/// What the object-member marks read of the file once: the member writes
/// and reassignments (`MemberWrites`), and each object literal's overridden
/// members, made the first time one of its members asks.
pub struct FileWrites<'t> {
    members: super::bindings::MemberWrites<'t>,
    overridden: HashMap<usize, HashSet<usize>>,
}

impl<'t> FileWrites<'t> {
    pub(super) fn new(root: Node<'t>) -> Self {
        FileWrites {
            members: super::bindings::MemberWrites::new(root),
            overridden: HashMap::new(),
        }
    }

    fn member_written(
        &mut self,
        identifier: Node<'t>,
        key: Option<&str>,
        mutable: bool,
        source: &[u8],
    ) -> bool {
        self.members
            .member_written(identifier, key, mutable, source)
    }

    pub(super) fn is_shadowed_at(&mut self, at: usize, name: &str, source: &[u8]) -> bool {
        self.members.is_shadowed_at(at, name, source)
    }

    /// `_overridden_later`: a later spread, same key or computed key of
    /// `object` may replace `member`'s value.
    fn overridden_later(&mut self, object: Node<'_>, member: Node<'_>, source: &[u8]) -> bool {
        self.overridden
            .entry(object.id())
            .or_insert_with(|| overridden_members(object, source))
            .contains(&member.id())
    }
}

/// `_object_holder_name`: the declarator, never written again (nor the
/// member written through it), or the default export an object literal is
/// the value of.
fn object_holder_name<'t>(
    object: Node<'t>,
    key: Option<&str>,
    source: &[u8],
    writes: &mut FileWrites<'t>,
) -> Option<String> {
    let mut holder = object.parent()?;
    while kind_in(holder, &OBJECT_WRAPPERS) {
        holder = holder.parent()?;
    }
    if holder.kind() == sx::VARIABLE_DECLARATOR {
        let identifier = holder
            .child_by_field_name(sx::FIELD_NAME)
            .filter(|name| name.kind() == sx::IDENTIFIER)?;
        let name = text(identifier, source);
        if name.is_empty() {
            return None;
        }
        let mutable = holder
            .parent()
            .and_then(|declaration| declaration.child_by_field_name(sx::FIELD_KIND))
            .is_none_or(|kind| kind.kind() != sx::CONST);
        return (!writes.member_written(identifier, key, mutable, source)).then_some(name);
    }
    let default_export = holder.kind() == sx::EXPORT_STATEMENT
        && children(holder)
            .iter()
            .any(|child| child.kind() == sx::DEFAULT);
    default_export.then(|| DEFAULT_EXPORT.to_owned())
}

/// `object_literal_binding`: the name an object literal holding the
/// function is bound to.
pub(super) fn object_literal_binding<'t>(
    node: Node<'t>,
    source: &[u8],
    writes: &mut FileWrites<'t>,
) -> Option<String> {
    let mut member = node;
    let mut object = node.parent()?;
    if object.kind() == sx::PAIR {
        if !holds(object, sx::FIELD_VALUE, node) {
            return None;
        }
        member = object;
        object = object.parent()?;
    }
    if object.kind() != sx::OBJECT || writes.overridden_later(object, member, source) {
        return None;
    }
    let key = member_key(member, source);
    object_holder_name(object, key.as_deref(), source, writes)
}

/// `object_binding_qn`: the binding's name in the scope the member
/// registered in.
fn object_binding_qn<'t>(
    node: Node<'t>,
    member_qn: &str,
    source: &[u8],
    writes: &mut FileWrites<'t>,
) -> Option<String> {
    let binding = object_literal_binding(node, source, writes)?;
    let natural = member_qn.split(DUP_MARKER).next().unwrap_or(member_qn);
    let (scope, _) = natural.rsplit_once(DOT)?;
    Some(format!("{scope}{DOT}{binding}"))
}

/// `_holds_module_export`: `export default (function f ...)`,
/// `module.exports = ...` and `exports = ...`.
fn holds_module_export(holder: Node<'_>, value: Node<'_>, source: &[u8]) -> bool {
    if holder.kind() == sx::EXPORT_STATEMENT {
        return true;
    }
    let Some(target) = assignment_target(holder, value) else {
        return false;
    };
    match target.kind() {
        sx::IDENTIFIER => text(target, source) == "exports",
        sx::MEMBER_EXPRESSION => {
            let owner = decoded(target.child_by_field_name(sx::FIELD_OBJECT), source);
            let member = decoded(target.child_by_field_name(sx::FIELD_PROPERTY), source);
            owner.as_deref() == Some("module") && member.as_deref() == Some("exports")
        }
        _ => false,
    }
}

/// `_assignment_target`: the left side of the assignment `value` is the
/// right side of.
fn assignment_target<'t>(holder: Node<'t>, value: Node<'t>) -> Option<Node<'t>> {
    if holder.kind() != sx::ASSIGNMENT_EXPRESSION || !holds(holder, sx::FIELD_RIGHT, value) {
        return None;
    }
    holder.child_by_field_name(sx::FIELD_LEFT)
}

/// `_stored_under_name`: the key, assignment target or binding a value is
/// stored under.
fn stored_under_name(holder: Node<'_>, value: Node<'_>, source: &[u8]) -> Option<String> {
    if holder.kind() == sx::PAIR {
        let key = holder.child_by_field_name(sx::FIELD_KEY)?;
        if !holds(holder, sx::FIELD_VALUE, value) {
            return None;
        }
        return Some(text(key, source));
    }
    if holder.kind() == sx::ASSIGNMENT_EXPRESSION {
        let target = assignment_target(holder, value).map(|target| {
            if target.kind() == sx::MEMBER_EXPRESSION {
                target.child_by_field_name(sx::FIELD_PROPERTY)
            } else {
                Some(target)
            }
        });
        return decoded(target.flatten(), source);
    }
    held_binding_name(holder, value, source)
}

/// The value `node` is once wrapped, and what holds that.
fn wrapped_value<'t>(node: Node<'t>, ancestry: &Ancestry<'t>) -> (Node<'t>, Option<Node<'t>>) {
    let mut value = node;
    let mut holder = ancestry.parent(node);
    while let Some(wrapper) = holder.filter(|holder| kind_in(*holder, &BINDING_WRAPPERS)) {
        value = wrapper;
        holder = ancestry.parent(wrapper);
    }
    (value, holder)
}

/// `named_expression_binding`: the public name of a named function stored
/// under a local or a member.
pub fn named_expression_binding<'t>(
    node: Node<'t>,
    source: &[u8],
    ancestry: &Ancestry<'t>,
) -> Option<String> {
    if !is_named_expression(node) {
        return None;
    }
    let (value, holder) = wrapped_value(node, ancestry);
    let holder = holder.filter(|holder| !holds_module_export(*holder, value, source))?;
    if holder.kind() == sx::FIELD_DEFINITION && holds(holder, sx::FIELD_VALUE, value) {
        if let Some(property) = holder.child_by_field_name(sx::FIELD_PROPERTY) {
            return Some(text(property, source));
        }
    }
    if let Some(target) = assignment_target(holder, value) {
        // Constructor-parented prototype members have a dedicated pass.
        if !kind_in(target, &NAMED_TARGETS) || text(target, source).contains(PROTOTYPE) {
            return None;
        }
    }
    stored_under_name(holder, value, source)
}

/// `named_expression_binding` where it says something: a field the parser
/// found no name for (`class C { = function given() {} }`) leaves its function
/// the name of its own.
fn stored_name<'t>(node: Node<'t>, source: &[u8], ancestry: &Ancestry<'t>) -> Option<String> {
    named_expression_binding(node, source, ancestry).filter(|name| !name.is_empty())
}

/// `registered_function_name`: the simple name pass 2 registers a function
/// under, its own, that of what it is stored in, or its position's.
pub(super) fn registered_name<'t>(
    function: Node<'t>,
    source: &[u8],
    ancestry: &Ancestry<'t>,
) -> String {
    if let Some(name) =
        stored_name(function, source, ancestry).or_else(|| own_name(function, source))
    {
        return name;
    }
    let (value, holder) = wrapped_value(function, ancestry);
    holder
        .filter(|holder| !holds_module_export(*holder, value, source))
        .filter(|holder| {
            assignment_target(*holder, value).is_none_or(|target| kind_in(target, &NAMED_TARGETS))
        })
        .and_then(|holder| stored_under_name(holder, value, source))
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| {
            let start = function.start_position();
            format!("{ANONYMOUS}{}_{}", start.row, start.column)
        })
}

/// The targets an assigned function takes its name from: `run = ...` and
/// `exports.run = ...`, not `exports['run'] = ...`.
const NAMED_TARGETS: [&str; 2] = [sx::IDENTIFIER, sx::MEMBER_EXPRESSION];

/// Whether `node` is a function expression with a name of its own.
fn is_named_expression(node: Node<'_>) -> bool {
    kind_in(node, &[sx::FUNCTION_EXPRESSION, sx::GENERATOR_FUNCTION])
        && node.child_by_field_name(sx::FIELD_NAME).is_some()
}

/// `name_is_body_scoped`: a named function expression stored under another
/// name, or none, whose name only its own body can call.
pub(super) fn name_is_body_scoped<'t>(
    node: Node<'t>,
    source: &[u8],
    ancestry: &Ancestry<'t>,
) -> bool {
    if !is_named_expression(node) {
        return false;
    }
    let (value, holder) = wrapped_value(node, ancestry);
    let Some(holder) = holder else {
        return true;
    };
    if holds_module_export(holder, value, source)
        || named_expression_binding(node, source, ancestry).is_some_and(|name| !name.is_empty())
    {
        return false;
    }
    decoded(node.child_by_field_name(sx::FIELD_NAME), source)
        != stored_under_name(holder, value, source)
}

/// `_mark_object_member`: an object member's mark, and the binding its
/// object is reached through when it has one.
pub(super) fn object_member_marks<'t>(
    node: Node<'t>,
    qualified_name: &str,
    source: &[u8],
    writes: &mut FileWrites<'t>,
    properties: &mut Properties,
) {
    properties.push((IS_OBJECT_MEMBER, Value::Bool(true)));
    if let Some(binding) = object_binding_qn(node, qualified_name, source, writes) {
        properties.push((OBJECT_BINDING, Value::Text(binding)));
    }
}

/// `_mark_js_ts_name_scope`: an object member's marks and a body-scoped
/// name's.
fn name_scope<'t>(
    file: &mut File<'_, 't>,
    node: Node<'t>,
    qualified_name: &str,
    properties: &mut Properties,
) {
    let (source, ancestry) = (file.reader.source, &file.reader.ancestry);
    if is_object_literal_method(node, source, ancestry) {
        object_member_marks(node, qualified_name, source, &mut file.writes, properties);
    }
    if name_is_body_scoped(node, source, ancestry) {
        properties.push((IS_BODY_SCOPED_NAME, Value::Bool(true)));
    }
}

// ------------------------------------------------------------------ a file

/// Where a function the file registered starts: its line from 1 and its
/// byte column (`function_span_key` within one module).
pub type Span = (usize, usize);

/// A node's span key.
pub fn span(node: Node<'_>) -> Span {
    let start = node.start_position();
    (start.row + 1, start.column)
}

/// Where a function the file registered landed (`FunctionLocation`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Location {
    pub kind: Kind,
    pub qualified_name: String,
    /// Whether a pass named it: false for a function known by its position
    /// alone (`is_named`).
    pub is_named: bool,
    /// The class a member is registered for (`container_qn`).
    pub container: Option<String>,
    /// Whether it is a member declared without a body
    /// (`_is_bodiless_ts_member`): an interface's, an object type's or an
    /// `abstract` one, which never runs itself.
    pub is_bodiless: bool,
}

impl Location {
    /// One a pass named, for no class.
    pub fn named(kind: Kind, qualified_name: &str) -> Location {
        Location {
            kind,
            qualified_name: qualified_name.to_owned(),
            is_named: true,
            container: None,
            is_bodiless: false,
        }
    }
}

/// `_generate_anonymous_function_name`: a function no pass names is known
/// by its position, an invoked one by how it is invoked.
fn anonymous_name(node: Node<'_>) -> String {
    let start = node.start_position();
    let at = format!("{}_{}", start.row, start.column);
    let parent = node.parent();
    if let Some(parent) = parent.filter(|parent| parent.kind() == sx::PARENTHESIZED_EXPRESSION) {
        let invoked = parent.parent().is_some_and(|call| {
            call.kind() == sx::CALL_EXPRESSION && holds(call, sx::FIELD_FUNCTION, parent)
        });
        if invoked {
            let shape = if node.kind() == sx::ARROW_FUNCTION {
                IIFE_ARROW
            } else {
                IIFE_FUNCTION
            };
            return format!("{IIFE}{shape}_{at}");
        }
    }
    let called = parent.is_some_and(|call| {
        call.kind() == sx::CALL_EXPRESSION && holds(call, sx::FIELD_FUNCTION, node)
    });
    if called {
        format!("{IIFE_DIRECT}{at}")
    } else {
        format!("{ANONYMOUS}{at}")
    }
}

/// What contains a definition, as pass 2 decides it when it registers one
/// (`_emit_or_defer_defines`, `ingest_method`), for the rows
/// (`rows`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Containment {
    /// DEFINES from its module, which pass 2 writes at once.
    Module,
    /// DEFINES_METHOD from the class, interface or enum it is a member of,
    /// under the label the registry gave that then.
    Member {
        label: &'static str,
        qualified_name: String,
    },
    /// DEFINES from a function or method, or from a prototype member's
    /// constructor, which waits for the end of stage 6
    /// (`resolve_deferred_parent_links`): the name pass 2 guessed, and the
    /// function or method written around it to fall back on, with its
    /// label.
    Deferred {
        qualified_name: String,
        fallback: Option<(&'static str, String)>,
    },
}

impl Containment {
    /// A definition at its module's level, or one whose parent is
    /// `enclosing`, which waits with no fallback.
    pub fn of(enclosing: Option<(&'static str, String)>) -> Containment {
        match enclosing {
            Some((_, qualified_name)) => Containment::Deferred {
                qualified_name,
                fallback: None,
            },
            None => Containment::Module,
        }
    }
}

/// `_determine_function_parent`: the function or method a definition at
/// `node`, registered as `qualified_name`, is written in, with the label
/// pass 2 guesses for it; None for one its module holds. Namespaces and
/// classes are passed over: only a function contains.
pub(super) fn enclosing_parent<'t>(
    file: &File<'_, 't>,
    node: Node<'t>,
    qualified_name: &str,
) -> Option<(&'static str, String)> {
    let ancestry = &file.reader.ancestry;
    let mut current = ancestry.parent(node);
    while let Some(here) = current.filter(|here| here.kind() != sx::PROGRAM) {
        if kind_in(here, &FUNCTION_TYPES) {
            return enclosing_function(file, here, qualified_name);
        }
        current = ancestry.parent(here);
    }
    None
}

/// `_enclosing_function_parent` for JS/TS: the name the file registered the
/// function's span under, when it did and that is another name; else the
/// name the function would take, rebuilt from its node, when that is not
/// the child's own.
fn enclosing_function<'t>(
    file: &File<'_, 't>,
    function: Node<'t>,
    qualified_name: &str,
) -> Option<(&'static str, String)> {
    if let Some(recorded) = file.locations.get(&span(function)) {
        if recorded.qualified_name != qualified_name
            && file.names.contains(&recorded.qualified_name)
        {
            return Some((recorded.kind.label(), recorded.qualified_name.clone()));
        }
    }
    let ancestry = &file.reader.ancestry;
    let label = if is_method_node(function, ancestry) {
        Kind::Method
    } else {
        Kind::Function
    };
    let source = file.reader.source;
    let identity = function_identity(file, function)
        .unwrap_or_else(|| anonymous_identity(function, source, file.module_qn, ancestry));
    (identity.qualified_name != qualified_name).then(|| (label.label(), identity.qualified_name))
}

/// `_resolve_generic_function` for a function with no name: its position's
/// name under the functions and classes around it.
fn anonymous_identity<'t>(
    node: Node<'t>,
    source: &[u8],
    module_qn: &str,
    ancestry: &Ancestry<'t>,
) -> Identity {
    let name = anonymous_name(node);
    let qualified_name = nested_parts(node, source, ancestry).map_or_else(
        || qualified(module_qn, &[], &name),
        |parts| qualified(module_qn, &parts, &name),
    );
    Identity {
        qualified_name,
        name,
    }
}

/// What pass 2 keeps while it registers one file: the file's
/// registrations, where each function landed, its rows so far, and the
/// functions with no name the function pass held back.
pub struct File<'r, 't> {
    pub root: Node<'t>,
    pub path: &'r str,
    pub module_qn: &'r str,
    pub reader: Reader<'r, 't>,
    pub names: Names<'r>,
    pub locations: HashMap<Span, Location>,
    /// Two names one function is registered under
    /// (`mark_same_definition`).
    pub same_definitions: Vec<(String, String)>,
    /// The parameters each function and method calls
    /// (`mark_callable_params`), of those that call one.
    pub callable_params: Vec<(String, Vec<(String, usize)>)>,
    pub rows: Vec<NodeRow>,
    pub writes: FileWrites<'t>,
    pub prototypes: Prototypes<'t>,
    pub deferred: Vec<(Node<'t>, Identity)>,
    pub classes: Vec<parents::ClassParents>,
    /// How many registrations the file had made when each class's parents
    /// were read: the registry they are resolved against (`fold`).
    pub class_marks: Vec<usize>,
    /// What contains each definition of `rows`, the Module's aside.
    pub containment: Vec<Containment>,
    /// The capture groups the run asks members for.
    pub groups: Groups,
    /// The module's constants, then the definitions' parameters, fields and
    /// enum variants, and what pass 2 queues of them for after stage 6, in its order (`facts`).
    pub members: Vec<Member>,
    pub pending: Pending,
    /// What finds a name an invalid byte cut short, where the file can hold
    /// one, and those found.
    pub cuts: Option<CutNames<'r>>,
    pub cut_names: Vec<String>,
}

impl<'t> File<'_, 't> {
    /// Keep `name`, read of the definition `node`, if an invalid byte cut it
    /// short (`warn_if_name_truncated`).
    fn check_name(&mut self, node: Node<'t>, name: Option<&str>) {
        let (Some(cuts), Some(name)) = (&self.cuts, name.filter(|name| !name.is_empty())) else {
            return;
        };
        let token = name_token(node, name, self.reader.source, &self.reader.ancestry);
        if cuts.cut(name, token) {
            self.cut_names.push(name.to_owned());
        }
    }

    /// Whether a literal written to a constructor's prototype holds `node`
    /// (`prototypes.literal_member`).
    pub fn is_prototype_member(&self, node: Node<'t>) -> bool {
        self.prototypes
            .literal_member(node, self.reader.source, &self.reader.ancestry)
            .is_some()
    }

    /// `function_locations[span] = location`.
    pub fn locate(&mut self, node: Node<'_>, kind: Kind, qualified_name: &str) {
        self.locations
            .insert(span(node), Location::named(kind, qualified_name));
    }

    /// `mark_callable_params`.
    fn mark_callable_params(&mut self, function: Node<'t>, qualified_name: &str) {
        let invoked = invoked_parameters(function, self.reader.source);
        if !invoked.is_empty() {
            self.callable_params
                .push((qualified_name.to_owned(), invoked));
        }
    }

    /// A definition's row, and what contains it.
    pub fn push(&mut self, row: NodeRow, containment: Containment) {
        self.rows.push(row);
        self.containment.push(containment);
    }

    /// What the definition registered as `kind` under `qualified_name`
    /// declares and annotates, where pass 2 writes and queues it, right
    /// after its node.
    pub fn declare(&mut self, kind: Kind, qualified_name: &str, members: Members) {
        let owner = Owner {
            label: kind.label(),
            registered: kind.registry_label(),
            qualified_name,
            module_qn: self.module_qn,
            path: self.path,
        };
        owner.add(members, &mut self.members, &mut self.pending);
    }
}

/// What the engine extracts of one file: its rows in pass 2's order, what
/// contains each definition among them, its definitions' members and
/// pending facts (`facts`), where each function and method landed, the
/// tables the module extras fill, the parameters its functions call, each
/// class's parents, its registrations with what they read (`Names`) and
/// where each class's parents were read among them, and the start bytes of
/// the overload signatures folded (TypeScript's alone, sorted).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Extracted {
    pub rows: Vec<NodeRow>,
    /// One for each row but the Module's, in order.
    pub containment: Vec<Containment>,
    /// The module's constants, then the definitions' parameters, fields and
    /// enum variants, in the order pass 2 writes them.
    pub members: Vec<Member>,
    /// Their type facts and declared types, in the order pass 2 queues
    /// them; the file's IMPORTS entries are the fold's (`rows`).
    pub pending: Pending,
    pub locations: HashMap<Span, Location>,
    pub same_definitions: Vec<(String, String)>,
    pub callable_params: Vec<(String, Vec<(String, usize)>)>,
    pub extras: Extras,
    pub classes: Vec<parents::ClassParents>,
    /// The names an invalid byte cut short (`cut_names`), which the run
    /// warns of.
    pub cut_names: Vec<String>,
    pub registrations: Vec<Registration>,
    pub read: Vec<String>,
    pub line_claims: Vec<String>,
    pub class_marks: Vec<usize>,
    pub folded: Option<Vec<usize>>,
}

/// One file's rows in pass 2's order: its Module's, then each function's,
/// then each class's followed by its members', then the module extras',
/// under the names its registrations give them.
pub fn extract<'r>(
    root: Node<'_>,
    source: &'r [u8],
    grammar: Grammar,
    path: &'r str,
    module_qn: &'r str,
    rules: &'r WalkRules<'r>,
    names: Names<'r>,
) -> Extracted {
    let interface = rules
        .interface(grammar)
        .map(|(language, interface, scopes)| {
            interface_fingerprint(root, source, language, interface, scopes)
        });
    let module = props::module(path, docs::module_docstring(root, source), interface);
    let mut file = File {
        root,
        path,
        module_qn,
        reader: Reader {
            grammar,
            source,
            rules: rules.trees,
            siblings: docs::SiblingIndex::default(),
            exports: Exports::new(root, source),
            ancestry: Ancestry::of(root),
        },
        names,
        locations: HashMap::new(),
        same_definitions: Vec::new(),
        callable_params: Vec::new(),
        rows: vec![NodeRow::new(MODULE, module_qn, module)],
        writes: FileWrites::new(root),
        prototypes: Prototypes::default(),
        deferred: Vec::new(),
        classes: Vec::new(),
        class_marks: Vec::new(),
        containment: Vec::new(),
        groups: rules.groups,
        members: Vec::new(),
        pending: Pending::default(),
        cuts: CutNames::of(root, source),
        cut_names: Vec::new(),
    };
    if let Some(limit) = file.groups.constants {
        let declared = facts::declared_constants(root, source, &file.reader.siblings, limit);
        file.members = facts::constant_members(module_qn, declared);
    }
    let captures = Captures::of(root, grammar);
    let folded = if grammar.is_typescript() {
        overloads::folded(&captures.functions, source)
    } else {
        HashSet::new()
    };
    functions(&mut file, &captures, &folded);
    for class in &captures.classes {
        if file.cuts.is_some() {
            let written = js_get_name(*class, source, &file.reader.ancestry);
            file.check_name(*class, written.as_deref());
        }
        let Some(identity) = class_identity(*class, source, module_qn, &file.reader.ancestry)
        else {
            continue;
        };
        let kind = Kind::of_class(*class);
        let start = class.start_position();
        let name = file
            .names
            .register(&identity.qualified_name, start.row + 1, start.column, kind);
        let properties = props::declaration(*class, &identity.name, &file.reader);
        let containment = Containment::of(enclosing_parent(&file, *class, &name));
        file.push(NodeRow::new(kind.label(), &name, properties), containment);
        let declared = facts::declaration(
            *class,
            kind,
            grammar.is_typescript(),
            (source, &file.reader.siblings),
            file.groups,
        );
        file.declare(kind, &name, declared);
        parents::record(&mut file, *class, &name, kind);
        file.class_marks.push(file.names.registrations.len());
        members(
            &mut file,
            (*class, kind),
            &name,
            &captures.functions,
            &folded,
        );
    }
    let extras = extras::module_extras(&mut file);
    let registrations = std::mem::take(&mut file.names.registrations);
    let (read, line_claims) = file.names.into_reads();
    let folded = grammar.is_typescript().then(|| {
        let mut starts: Vec<usize> = folded.into_iter().collect();
        starts.sort_unstable();
        starts
    });
    debug_assert_eq!(file.containment.len() + 1, file.rows.len());
    Extracted {
        rows: file.rows,
        containment: file.containment,
        members: file.members,
        pending: file.pending,
        locations: file.locations,
        same_definitions: file.same_definitions,
        callable_params: file.callable_params,
        extras,
        classes: file.classes,
        cut_names: file.cut_names,
        registrations,
        read,
        line_claims,
        class_marks: file.class_marks,
        folded,
    }
}

/// `_ingest_all_functions`: each capture but a class's member and a folded
/// overload, named and registered, or held back for the end of the file
/// when it has no name.
fn functions<'t>(file: &mut File<'_, 't>, captures: &Captures<'t>, folded: &HashSet<usize>) {
    let source = file.reader.source;
    let has_classes = !captures.classes.is_empty();
    for node in &captures.functions {
        if (has_classes && is_method_node(*node, &file.reader.ancestry))
            || folded.contains(&node.start_byte())
        {
            continue;
        }
        if file.cuts.is_some() && !file.is_prototype_member(*node) {
            let written = js_get_name(*node, source, &file.reader.ancestry);
            file.check_name(*node, written.as_deref());
        }
        let Some(identity) = function_identity(file, *node) else {
            let identity = anonymous_identity(*node, source, file.module_qn, &file.reader.ancestry);
            file.deferred.push((*node, identity));
            continue;
        };
        register_function(file, *node, &identity);
    }
}

/// `_register_function` for JS/TS: the name the registry hands out, the
/// function pass's properties and name-scope marks, and the location.
pub(super) fn register_function<'t>(file: &mut File<'_, 't>, node: Node<'t>, identity: &Identity) {
    let start = node.start_position();
    let name = file.names.register(
        &identity.qualified_name,
        start.row + 1,
        start.column,
        Kind::Function,
    );
    let mut properties = props::function(node, &identity.name, &file.reader);
    let member = file.is_prototype_member(node);
    if member {
        props::unexport(&mut properties);
    }
    name_scope(file, node, &name, &mut properties);
    file.locate(node, Kind::Function, &name);
    let containment = match name.rsplit_once(DOT) {
        Some((constructor, _)) if member => Containment::Deferred {
            qualified_name: constructor.to_owned(),
            fallback: None,
        },
        _ => Containment::of(enclosing_parent(file, node, &name)),
    };
    file.push(
        NodeRow::new(Kind::Function.label(), &name, properties),
        containment,
    );
    let declared = facts::callable(node, file.reader.source, file.groups);
    file.declare(Kind::Function, &name, declared);
    file.mark_callable_params(node, &name);
}

/// The captures that start and end inside `body`. The captures are sorted
/// by their start, so the body's are one run of them, found by halving:
/// reading every capture of the file for each class costs a file of many
/// classes the square of their number.
pub(super) fn body_captures<'c, 't>(
    body: Node<'t>,
    functions: &'c [Node<'t>],
) -> impl Iterator<Item = &'c Node<'t>> {
    let (start, end) = (body.start_byte(), body.end_byte());
    let first = functions.partition_point(|node| node.start_byte() < start);
    let last = functions.partition_point(|node| node.start_byte() <= end);
    functions[first..last]
        .iter()
        .filter(move |node| node.end_byte() <= end)
}

/// `_ingest_class_methods`: each member of the class's body that belongs
/// to it directly, registered under the class's name, `kind`, and located
/// there.
fn members<'t>(
    file: &mut File<'_, 't>,
    (class, kind): (Node<'t>, Kind),
    class_qn: &str,
    functions: &[Node<'t>],
    folded: &HashSet<usize>,
) {
    let source = file.reader.source;
    let mut seen = HashSet::new();
    for member in declared_methods(class, functions) {
        if folded.contains(&member.start_byte())
            || !belongs_directly(member, class)
            || file.groups.no_local_methods && is_in_function(member, &file.reader.ancestry)
            || repeats_member_signature(member, source, &mut seen)
        {
            continue;
        }
        let Some(member_name) = member_name(member, source, &file.reader.ancestry) else {
            continue;
        };
        file.check_name(member, Some(&member_name));
        let start = member.start_position();
        let natural = format!("{class_qn}{DOT}{member_name}");
        let name = file
            .names
            .register(&natural, start.row + 1, start.column, Kind::Method);
        let properties: Properties = props::method(member, &member_name, &file.reader);
        let container = Containment::Member {
            label: file.names.container_kind(class_qn, kind).label(),
            qualified_name: class_qn.to_owned(),
        };
        file.push(
            NodeRow::new(Kind::Method.label(), &name, properties),
            container,
        );
        let declared = facts::callable(member, source, file.groups);
        file.declare(Kind::Method, &name, declared);
        file.mark_callable_params(member, &name);
        let landed = Location {
            container: Some(class_qn.to_owned()),
            is_bodiless: kind_in(member, &BODILESS_MEMBERS),
            ..Location::named(Kind::Method, &name)
        };
        file.locations.insert(span(member), landed);
    }
}
