//! Each JS/TS class's parents as the class pass reads them
//! (`create_class_relationships` in
//! `codebase_rag/parsers/class_ingest/relationships.py`, with
//! `extract_parent_classes_with_sites` and
//! `extract_implemented_interfaces_with_sites` in `parent_extraction.py`):
//!
//! - a class's `extends`: JavaScript's one expression, or TypeScript's
//!   `extends_clause`, whose first name or mixin call only counts; a mixin
//!   call (`extends A(B(C))`) gives the names among its arguments, depth
//!   first;
//! - an interface's `extends`, each named type;
//! - a class's, an abstract class's or an enum's `implements`, each named
//!   type.
//!
//! Each reference is the name as written and where (`_node_site`). What it
//! names is the module's import of that name when there is one
//! (`resolve_js_ts_parent_class`, `resolve_class_name`'s first tier); any
//! other is the fold's, which searches the registry as the walk stands. The
//! `extends` list replaces what `class_inheritance` held for the class,
//! but a TypeScript class and an interface of one name append to each
//! other's (`append`).

use std::collections::HashMap;

use tree_sitter::Node;

use super::extract::{File, Kind};
use super::extras::{site, Site};
use super::syntax as sx;
use crate::engine::go::extract::{children, named_children, text};

#[cfg(test)]
mod tests;

/// What a heritage clause's parent may be written as
/// (`JS_TS_PARENT_REF_TYPES`).
const PARENT_REFS: [&str; 2] = [sx::IDENTIFIER, sx::MEMBER_EXPRESSION];
/// What a type heritage names (`TS_HERITAGE_TYPE_NAME_TYPES`).
const TYPE_NAMES: [&str; 2] = [sx::TYPE_IDENTIFIER, sx::NESTED_TYPE_IDENTIFIER];
/// The declarations that can implement an interface.
const IMPLEMENTERS: [&str; 3] = [
    sx::CLASS_DECLARATION,
    sx::ABSTRACT_CLASS_DECLARATION,
    sx::ENUM_DECLARATION,
];

/// A parent as written: its name and where, and what the module's imports
/// bind that name to, once they are resolved (`resolve`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParentRef {
    pub written: String,
    pub site: Site,
    pub imported: Option<String>,
}

/// One class's parents, in the order the class pass reads them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClassParents {
    pub qualified_name: String,
    pub label: &'static str,
    /// A TypeScript class and interface of one name: its `extends` add to
    /// what the other declared.
    pub append: bool,
    pub extends: Vec<ParentRef>,
    pub implements: Vec<ParentRef>,
}

/// `create_class_relationships` for the class just registered as
/// `qualified_name`.
pub fn record(file: &mut File<'_, '_>, class: Node<'_>, qualified_name: &str, kind: Kind) {
    let source = file.reader.source;
    let mut extends = Vec::new();
    if let Some(heritage) = first_of(class, sx::CLASS_HERITAGE) {
        heritage_parents(heritage, source, &mut extends);
    }
    if class.kind() == sx::INTERFACE_DECLARATION {
        if let Some(clause) = first_of(class, sx::EXTENDS_TYPE_CLAUSE) {
            type_names(clause, source, &mut extends);
        }
    }
    let mut implements = Vec::new();
    if IMPLEMENTERS.contains(&class.kind()) {
        if let Some(clause) =
            first_of(class, sx::CLASS_HERITAGE).and_then(|h| first_of(h, sx::IMPLEMENTS_CLAUSE))
        {
            type_names(clause, source, &mut implements);
        }
    }
    file.classes.push(ClassParents {
        qualified_name: qualified_name.to_owned(),
        label: kind.label(),
        append: file.names.is_twin(qualified_name),
        extends,
        implements,
    });
}

/// `find_child_by_type`.
fn first_of<'t>(node: Node<'t>, kind: &str) -> Option<Node<'t>> {
    children(node)
        .into_iter()
        .find(|child| child.kind() == kind)
}

fn reference(node: Node<'_>, source: &[u8], out: &mut Vec<ParentRef>) {
    let written = text(node, source);
    if !written.is_empty() {
        out.push(ParentRef {
            written,
            site: site(node),
            imported: None,
        });
    }
}

/// `_extract_js_ts_heritage_parents_with_sites`.
fn heritage_parents(heritage: Node<'_>, source: &[u8], out: &mut Vec<ParentRef>) {
    let parts = children(heritage);
    for (at, child) in parts.iter().enumerate() {
        if child.kind() == sx::EXTENDS_CLAUSE {
            extends_clause_parents(*child, source, out);
            break;
        }
        if at == 0 || parts[at - 1].kind() != sx::EXTENDS {
            continue;
        }
        if PARENT_REFS.contains(&child.kind()) {
            reference(*child, source, out);
        } else if child.kind() == sx::CALL_EXPRESSION {
            mixin_parents(*child, source, out);
        }
    }
}

/// `_extract_from_extends_clause_with_sites`: the first name, or the
/// names among the first mixin call's arguments, as JavaScript reads its
/// one expression.
fn extends_clause_parents(clause: Node<'_>, source: &[u8], out: &mut Vec<ParentRef>) {
    for part in children(clause) {
        if part.kind() == sx::CALL_EXPRESSION {
            mixin_parents(part, source, out);
            return;
        }
        if PARENT_REFS.contains(&part.kind()) && !text(part, source).is_empty() {
            reference(part, source, out);
            return;
        }
    }
}

/// `_extract_mixin_parent_classes_with_sites`: each name among a mixin
/// call's arguments, a nested call's in its place, depth first. The walk
/// keeps a stack of argument lists of its own, so a call nested deeper
/// than a worker's stack holds a call per level is read too.
fn mixin_parents(call: Node<'_>, source: &[u8], out: &mut Vec<ParentRef>) {
    let mut pending: Vec<std::vec::IntoIter<Node<'_>>> = first_of(call, sx::ARGUMENTS)
        .map(|arguments| children(arguments).into_iter())
        .into_iter()
        .collect();
    while let Some(arguments) = pending.last_mut() {
        let Some(argument) = arguments.next() else {
            pending.pop();
            continue;
        };
        if argument.kind() == sx::CALL_EXPRESSION {
            pending.extend(
                first_of(argument, sx::ARGUMENTS).map(|nested| children(nested).into_iter()),
            );
        } else if argument.kind() == sx::IDENTIFIER {
            reference(argument, source, out);
        }
    }
}

/// The named types of an interface's `extends` or a class's `implements`
/// (`_ts_heritage_type_node`).
fn type_names(clause: Node<'_>, source: &[u8], out: &mut Vec<ParentRef>) {
    for child in named_children(clause) {
        let named = if child.kind() == sx::GENERIC_TYPE {
            child.child_by_field_name(sx::FIELD_NAME)
        } else {
            Some(child)
        };
        if let Some(named) = named.filter(|named| TYPE_NAMES.contains(&named.kind())) {
            reference(named, source, out);
        }
    }
}

/// `resolve_js_ts_parent_class`'s and `resolve_class_name`'s first tier:
/// each parent the module's import map binds is what it binds. The rest
/// the fold resolves against the registry as the walk stands.
pub fn resolve(classes: &mut [ClassParents], mapping: &[(String, String)]) {
    let bound: HashMap<&str, &str> = mapping
        .iter()
        .map(|(local, target)| (local.as_str(), target.as_str()))
        .collect();
    for class in classes {
        for parent in class.extends.iter_mut().chain(class.implements.iter_mut()) {
            parent.imported = bound
                .get(parent.written.as_str())
                .map(|target| (*target).to_owned());
        }
    }
}
