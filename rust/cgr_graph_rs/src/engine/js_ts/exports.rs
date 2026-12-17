//! Whether a JS/TS definition is part of its module's public surface
//! (`is_exported`): a port of `_js_ts_exported` in
//! `codebase_rag/parsers/export_detection.py`, rule for rule.
//!
//! A definition is exported unless it is a `private` member; it is when a
//! class expression a top-level CommonJS export holds encloses it, when an
//! `export` wraps it short of a function body, when a module-level `export
//! { ... }`, `export default`, `export =` or CommonJS export names the
//! binding it is declared in, or when its file is a classic script (no
//! import, export or CommonJS construct) and it sits at module level. The
//! two per-file scans, the names the export statements list and whether the
//! file is a module at all, are made once per file (`Exports`), as Python's
//! one-slot memos make them.

use std::cell::OnceCell;
use std::collections::HashSet;

use tree_sitter::Node;

use super::ancestry::Ancestry;
use super::syntax as sx;
use crate::engine::go::extract::{children, named_children, text};

/// Where an `export` ancestor stops counting: inside a function body, or a
/// concise arrow's expression (`_JS_TS_EXPORT_STOP_TYPES`).
const EXPORT_STOPS: [&str; 2] = [sx::STATEMENT_BLOCK, sx::ARROW_FUNCTION];
/// The declarations that bind a module-level name
/// (`_JS_TS_BINDING_DECLARATION_TYPES`).
const BINDING_DECLARATIONS: [&str; 10] = [
    sx::FUNCTION_DECLARATION,
    sx::GENERATOR_FUNCTION_DECLARATION,
    sx::FUNCTION_SIGNATURE,
    sx::CLASS_DECLARATION,
    sx::ABSTRACT_CLASS_DECLARATION,
    sx::INTERFACE_DECLARATION,
    sx::ENUM_DECLARATION,
    sx::TYPE_ALIAS_DECLARATION,
    sx::INTERNAL_MODULE,
    sx::VARIABLE_DECLARATOR,
];
/// A class field whose `private` modifier a property arrow reads
/// (`_JS_TS_FIELD_DEFINITION_TYPES`).
const FIELD_DEFINITIONS: [&str; 2] = [sx::PUBLIC_FIELD_DEFINITION, sx::FIELD_DEFINITION];
/// Real function scopes (`_JS_TS_FUNCTION_SCOPE_TYPES`).
const FUNCTION_SCOPES: [&str; 5] = [
    sx::FUNCTION_DECLARATION,
    sx::GENERATOR_FUNCTION_DECLARATION,
    sx::FUNCTION_EXPRESSION,
    sx::ARROW_FUNCTION,
    sx::METHOD_DEFINITION,
];
/// What passes its operand's value through (`_JS_TS_VALUE_WRAPPER_TYPES`).
const VALUE_WRAPPERS: [&str; 4] = [
    sx::AS_EXPRESSION,
    sx::SATISFIES_EXPRESSION,
    sx::NON_NULL_EXPRESSION,
    sx::PARENTHESIZED_EXPRESSION,
];
const MODULE: &[u8] = b"module";
const EXPORTS: &[u8] = b"exports";
const MODULE_EXPORTS: &[u8] = b"module.exports";
const MODULE_EXPORTS_MEMBER: &[u8] = b"module.exports.";
const EXPORTS_MEMBER: &[u8] = b"exports.";
const REQUIRE_CALL: &[u8] = b"require(";

fn kind_in(node: Node<'_>, kinds: &[&str]) -> bool {
    kinds.contains(&node.kind())
}

fn bytes<'s>(node: Node<'_>, source: &'s [u8]) -> &'s [u8] {
    &source[node.byte_range()]
}

fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.windows(needle.len()).any(|part| part == needle)
}

/// Whether `child` is the node `parent`'s `field` holds.
fn holds(parent: Node<'_>, field: &str, child: Node<'_>) -> bool {
    parent
        .child_by_field_name(field)
        .is_some_and(|held| held.id() == child.id())
}

/// A file's two scans, each made the first time a definition asks.
pub struct Exports<'s> {
    root: Node<'s>,
    source: &'s [u8],
    names: OnceCell<HashSet<String>>,
    module: OnceCell<bool>,
}

impl<'s> Exports<'s> {
    pub fn new(root: Node<'s>, source: &'s [u8]) -> Self {
        Exports {
            root,
            source,
            names: OnceCell::new(),
            module: OnceCell::new(),
        }
    }

    /// `_js_ts_exported(node, name)`.
    pub fn is_exported(&self, node: Node<'s>, name: &str, ancestry: &Ancestry<'s>) -> bool {
        if private_member(node) {
            return false;
        }
        if in_commonjs_exported_class(node, self.source, ancestry)
            || has_export_ancestor(node, ancestry)
        {
            return true;
        }
        if self.named_by_module_export(node, name, ancestry) {
            return true;
        }
        module_root(node, ancestry).is_some() && !self.is_module(ancestry)
    }

    /// `_named_by_module_export`: whether a separate export names the
    /// module-level binding `node` is declared in, or `name` when none is.
    fn named_by_module_export(&self, node: Node<'s>, name: &str, ancestry: &Ancestry<'s>) -> bool {
        let names = self
            .names
            .get_or_init(|| export_list_names(self.root, self.source));
        if names.is_empty() {
            return false;
        }
        match module_binding_name(node, self.source, ancestry) {
            Some(binding) => names.contains(&binding),
            None => names.contains(name),
        }
    }

    /// `_has_module_construct`: whether any top-level statement is an
    /// import, an export or a CommonJS construct.
    fn is_module(&self, ancestry: &Ancestry<'s>) -> bool {
        *self.module.get_or_init(|| {
            children(self.root)
                .into_iter()
                .any(|statement| is_module_construct(statement, self.source, ancestry))
        })
    }
}

/// `_js_ts_private_member`: a `#name` member, or one marked `private`, read
/// on the field a property arrow is the value of.
fn private_member(node: Node<'_>) -> bool {
    let member = node
        .parent()
        .filter(|parent| {
            kind_in(*parent, &FIELD_DEFINITIONS) && holds(*parent, sx::FIELD_VALUE, node)
        })
        .unwrap_or(node);
    let members = children(member);
    if members
        .iter()
        .any(|child| child.kind() == sx::PRIVATE_PROPERTY_IDENTIFIER)
    {
        return true;
    }
    members
        .iter()
        .find(|child| child.kind() == sx::ACCESSIBILITY_MODIFIER)
        .is_some_and(|modifier| {
            children(*modifier)
                .iter()
                .any(|child| child.kind() == sx::PRIVATE)
        })
}

/// `_in_commonjs_exported_class`: inside a class expression that a
/// top-level CommonJS export assignment holds.
fn in_commonjs_exported_class<'t>(node: Node<'t>, source: &[u8], ancestry: &Ancestry<'t>) -> bool {
    let mut in_class = node.kind() == sx::CLASS;
    let mut child = node;
    let mut current = ancestry.parent(node);
    while let Some(here) = current {
        if here.kind() == sx::ASSIGNMENT_EXPRESSION {
            return in_class
                && holds(here, sx::FIELD_RIGHT, child)
                && is_top_level_commonjs_export(here, source, ancestry);
        }
        if kind_in(here, &FUNCTION_SCOPES) || kind_in(here, &EXPORT_STOPS) {
            return false;
        }
        if here.kind() == sx::CLASS {
            in_class = true;
        }
        child = here;
        current = ancestry.parent(here);
    }
    false
}

/// `_is_top_level_commonjs_export`: an assignment chain with a CommonJS
/// target on it, run at module load.
fn is_top_level_commonjs_export<'t>(
    assignment: Node<'t>,
    source: &[u8],
    ancestry: &Ancestry<'t>,
) -> bool {
    let mut exported = false;
    let mut current = assignment;
    loop {
        exported = exported
            || is_commonjs_export_target(current.child_by_field_name(sx::FIELD_LEFT), source);
        let (value, holder) = outermost_value(current, ancestry);
        match holder {
            Some(next)
                if next.kind() == sx::ASSIGNMENT_EXPRESSION
                    && holds(next, sx::FIELD_RIGHT, value) =>
            {
                current = next;
            }
            _ => return exported && runs_at_module_load(value, holder, ancestry),
        }
    }
}

/// `_outermost_value`: the node with its value wrappers, and its holder.
fn outermost_value<'t>(node: Node<'t>, ancestry: &Ancestry<'t>) -> (Node<'t>, Option<Node<'t>>) {
    let mut node = node;
    let mut parent = ancestry.parent(node);
    while let Some(wrapper) = parent.filter(|parent| kind_in(*parent, &VALUE_WRAPPERS)) {
        node = wrapper;
        parent = ancestry.parent(wrapper);
    }
    (node, parent)
}

/// `_runs_at_module_load`: a statement of its own, or a declarator's value,
/// at module level.
fn runs_at_module_load<'t>(
    value: Node<'t>,
    holder: Option<Node<'t>>,
    ancestry: &Ancestry<'t>,
) -> bool {
    let Some(holder) = holder else {
        return false;
    };
    let own_statement = if holder.kind() == sx::VARIABLE_DECLARATOR {
        holds(holder, sx::FIELD_VALUE, value)
    } else {
        holder.kind() == sx::EXPRESSION_STATEMENT
    };
    own_statement && module_root(holder, ancestry).is_some()
}

/// `_is_commonjs_export_target`: `module.exports`, `module.exports.X`,
/// `exports.X`, or one of the first two with a string key.
fn is_commonjs_export_target(target: Option<Node<'_>>, source: &[u8]) -> bool {
    let Some(target) = target else {
        return false;
    };
    if target.kind() == sx::MEMBER_EXPRESSION {
        let text = bytes(target, source);
        return text == MODULE_EXPORTS
            || text.starts_with(MODULE_EXPORTS_MEMBER)
            || text.starts_with(EXPORTS_MEMBER);
    }
    if target.kind() != sx::SUBSCRIPT_EXPRESSION {
        return false;
    }
    let object = target.child_by_field_name(sx::FIELD_OBJECT);
    let key = target.child_by_field_name(sx::FIELD_INDEX);
    object.is_some_and(|object| {
        let text = bytes(object, source);
        text == MODULE_EXPORTS || text == EXPORTS
    }) && key.is_some_and(|key| key.kind() == sx::STRING)
}

/// `_module_root`: the tree's root when no function encloses `node`.
fn module_root<'t>(node: Node<'t>, ancestry: &Ancestry<'t>) -> Option<Node<'t>> {
    let mut root = node;
    let mut current = ancestry.parent(node);
    while let Some(here) = current {
        if kind_in(here, &FUNCTION_SCOPES) {
            return None;
        }
        root = here;
        current = ancestry.parent(here);
    }
    Some(root)
}

/// `_has_export_ancestor`: an `export` around `node` short of a function
/// body.
fn has_export_ancestor<'t>(node: Node<'t>, ancestry: &Ancestry<'t>) -> bool {
    let mut current = ancestry.parent(node);
    while let Some(here) = current {
        if here.kind() == sx::EXPORT_STATEMENT {
            return true;
        }
        if kind_in(here, &EXPORT_STOPS) {
            return false;
        }
        current = ancestry.parent(here);
    }
    false
}

/// `_module_binding_name`: the outermost binding declaration around `node`
/// at module level, by its `name` field's text.
fn module_binding_name<'t>(
    node: Node<'t>,
    source: &[u8],
    ancestry: &Ancestry<'t>,
) -> Option<String> {
    let mut binding = kind_in(node, &BINDING_DECLARATIONS).then_some(node);
    let mut current = ancestry.parent(node);
    while let Some(here) = current {
        if kind_in(here, &EXPORT_STOPS) {
            return None;
        }
        if kind_in(here, &BINDING_DECLARATIONS) {
            binding = Some(here);
        }
        current = ancestry.parent(here);
    }
    let name = binding?.child_by_field_name(sx::FIELD_NAME)?;
    Some(text(name, source))
}

/// `_is_module_construct`: an import or export statement, or text that
/// calls `require` or touches `module.exports` or `exports`.
fn is_module_construct<'t>(statement: Node<'t>, source: &[u8], ancestry: &Ancestry<'t>) -> bool {
    if statement.kind() == sx::IMPORT_STATEMENT || statement.kind() == sx::EXPORT_STATEMENT {
        return true;
    }
    let text = bytes(statement, source);
    if contains(text, REQUIRE_CALL)
        || contains(text, MODULE_EXPORTS)
        || text.starts_with(EXPORTS_MEMBER)
    {
        return true;
    }
    contains(text, EXPORTS) && has_commonjs_export(statement, source, ancestry)
}

/// `_has_commonjs_export`: a top-level CommonJS export assignment anywhere
/// in `statement` short of a function body.
fn has_commonjs_export<'t>(statement: Node<'t>, source: &[u8], ancestry: &Ancestry<'t>) -> bool {
    let mut pending = vec![statement];
    while let Some(node) = pending.pop() {
        if kind_in(node, &FUNCTION_SCOPES) {
            continue;
        }
        if node.kind() == sx::ASSIGNMENT_EXPRESSION
            && is_top_level_commonjs_export(node, source, ancestry)
        {
            return true;
        }
        pending.extend(named_children(node));
    }
    false
}

/// `_module_export_list_names`: the local names the module-level export
/// statements and CommonJS export assignments publish.
fn export_list_names(root: Node<'_>, source: &[u8]) -> HashSet<String> {
    let mut names = HashSet::new();
    for statement in children(root) {
        match statement.kind() {
            sx::EXPORT_STATEMENT => names.extend(export_statement_names(statement, source)),
            sx::EXPRESSION_STATEMENT => names.extend(commonjs_export_names(statement, source)),
            _ => {}
        }
    }
    names
}

fn first_child_of_kind<'t>(node: Node<'t>, kind: &str) -> Option<Node<'t>> {
    children(node)
        .into_iter()
        .find(|child| child.kind() == kind)
}

/// `_export_statement_local_names`: an export clause's local names, or
/// `export default X` and `export = X`'s; none for a re-export.
fn export_statement_names(statement: Node<'_>, source: &[u8]) -> Vec<String> {
    if first_child_of_kind(statement, sx::STRING).is_some() {
        return Vec::new();
    }
    if let Some(clause) = first_child_of_kind(statement, sx::EXPORT_CLAUSE) {
        return children(clause)
            .into_iter()
            .filter(|specifier| specifier.kind() == sx::EXPORT_SPECIFIER)
            .filter_map(|specifier| first_child_of_kind(specifier, sx::IDENTIFIER))
            .map(|local| text(local, source))
            .collect();
    }
    if first_child_of_kind(statement, sx::DEFAULT).is_some()
        || first_child_of_kind(statement, sx::EQUALS).is_some()
    {
        if let Some(identifier) = first_child_of_kind(statement, sx::IDENTIFIER) {
            return vec![text(identifier, source)];
        }
    }
    Vec::new()
}

/// `_commonjs_export_local_names`: what a top-level `module.exports = ...`,
/// `exports.Y = X` or `module.exports.Y = X` names.
fn commonjs_export_names(statement: Node<'_>, source: &[u8]) -> Vec<String> {
    let Some(assignment) = named_children(statement).into_iter().next() else {
        return Vec::new();
    };
    if assignment.kind() != sx::ASSIGNMENT_EXPRESSION {
        return Vec::new();
    }
    let (Some(target), Some(value)) = (
        assignment.child_by_field_name(sx::FIELD_LEFT),
        assignment.child_by_field_name(sx::FIELD_RIGHT),
    ) else {
        return Vec::new();
    };
    if is_module_exports(target, source) {
        if value.kind() == sx::OBJECT {
            return object_identifier_values(value, source);
        }
        return identifier_names(value, source);
    }
    if target.kind() == sx::MEMBER_EXPRESSION
        && is_exports_object(target.child_by_field_name(sx::FIELD_OBJECT), source)
    {
        return identifier_names(value, source);
    }
    Vec::new()
}

/// `_is_module_exports`.
fn is_module_exports(node: Node<'_>, source: &[u8]) -> bool {
    node.kind() == sx::MEMBER_EXPRESSION
        && node
            .child_by_field_name(sx::FIELD_OBJECT)
            .is_some_and(|object| bytes(object, source) == MODULE)
        && node
            .child_by_field_name(sx::FIELD_PROPERTY)
            .is_some_and(|property| bytes(property, source) == EXPORTS)
}

/// `_is_exports_object`.
fn is_exports_object(node: Option<Node<'_>>, source: &[u8]) -> bool {
    match node {
        None => false,
        Some(node) if node.kind() == sx::IDENTIFIER => bytes(node, source) == EXPORTS,
        Some(node) => is_module_exports(node, source),
    }
}

/// `_object_identifier_values`: `{ X }` and `{ Y: X }` name X.
fn object_identifier_values(object: Node<'_>, source: &[u8]) -> Vec<String> {
    let mut names = Vec::new();
    for child in named_children(object) {
        if child.kind() == sx::SHORTHAND_PROPERTY_IDENTIFIER && !bytes(child, source).is_empty() {
            names.push(text(child, source));
        } else if child.kind() == sx::PAIR {
            if let Some(value) = child.child_by_field_name(sx::FIELD_VALUE) {
                names.extend(identifier_names(value, source));
            }
        }
    }
    names
}

/// `_identifier_names`.
fn identifier_names(node: Node<'_>, source: &[u8]) -> Vec<String> {
    if node.kind() == sx::IDENTIFIER && !bytes(node, source).is_empty() {
        return vec![text(node, source)];
    }
    Vec::new()
}
