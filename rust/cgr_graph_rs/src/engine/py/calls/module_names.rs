//! What a module's names hold once it has run
//! (`codebase_rag/parsers/py/module_vars.py`): `handler = real_handler` makes
//! `handler()` a call of `real_handler`, and `app = App()` makes `app()` one of
//! `App.__call__`, as long as nothing else binds the name.

use std::collections::HashMap;

use crate::engine::py::syntax as py;
use crate::engine::py::types::lookups::target_binds;
use crate::engine::py::types::scopes::{binding_targets, pattern_names, COMPREHENSIONS, IMPORTS};
use crate::engine::py::types::syntax_node::Syn;

const DEFINITIONS: [&str; 2] = [py::FUNCTION_DEFINITION, py::CLASS_DEFINITION];
/// Values that bind no name of the module where no `:=` is in it.
const VALUES: [&str; 6] = [
    py::LIST,
    py::TUPLE,
    py::SET,
    py::DICTIONARY,
    py::STRING,
    py::CALL,
];
const UNPACKED: [&str; 3] = [py::PATTERN_LIST, py::TUPLE_PATTERN, py::LIST_PATTERN];
const NAMES: [&str; 2] = [py::IDENTIFIER, py::ATTRIBUTE];
const WALRUS: &[u8] = b":=";
const GLOBAL: &[u8] = b"global";

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Holds {
    /// What another name holds: `X = f`, `X = mod.f`.
    Alias(String),
    /// What a call returns: `X = App()`.
    Instance(String),
    /// The `def` or the `class` of that name.
    Definition,
    Import,
    /// A package by `import a.b`, which several statements may name.
    Package,
    /// Any other value, or one of several.
    Unknown,
}

fn holds(source: &[u8], word: &[u8]) -> bool {
    source.windows(word.len()).any(|window| window == word)
}

/// `_held_by`: what a statement leaves in the one name it binds; None where it
/// binds nothing, as an annotation without a value does.
fn held_by(node: Syn<'_>) -> Option<Holds> {
    if node.one_of(&DEFINITIONS) {
        return Some(Holds::Definition);
    }
    if node.one_of(&IMPORTS) {
        let mut children = node.named().into_iter();
        let is_package =
            node.is(py::IMPORT_STATEMENT) && !children.any(|child| child.is(py::ALIASED_IMPORT));
        return Some(if is_package {
            Holds::Package
        } else {
            Holds::Import
        });
    }
    if !node.is(py::ASSIGNMENT) {
        return Some(Holds::Unknown);
    }
    let mut value = node.field(py::FIELD_RIGHT)?;
    while value.is(py::ASSIGNMENT) {
        match value.field(py::FIELD_RIGHT) {
            Some(following) => value = following,
            None => return Some(Holds::Unknown),
        }
    }
    let callee = value.is(py::CALL).then(|| value.field(py::FIELD_FUNCTION));
    let (is_call, named) = match callee {
        Some(callee) => (true, callee),
        None => (false, Some(value)),
    };
    let named = named.filter(|named| named.one_of(&NAMES));
    Some(match named.map(|named| named.text().into_owned()) {
        Some(name) if is_call => Holds::Instance(name),
        Some(name) => Holds::Alias(name),
        None => Holds::Unknown,
    })
}

/// `_star_import_at`.
fn is_star_import(node: Syn<'_>) -> bool {
    let mut children = node.named().into_iter();
    node.is(py::IMPORT_FROM_STATEMENT) && children.any(|child| child.is(py::WILDCARD_IMPORT))
}

/// `_declared_global`: the names any function declares `global`.
fn declared_global(root: Syn<'_>) -> Vec<String> {
    let mut names = Vec::new();
    let mut pending = vec![root];
    while let Some(node) = pending.pop() {
        if node.is(py::GLOBAL_STATEMENT) {
            names.extend(
                node.named()
                    .into_iter()
                    .map(|name| name.text().into_owned()),
            );
        } else {
            pending.extend(node.named());
        }
    }
    names
}

/// `module_names`: each name the module's own statements bind and what it
/// holds, wherever in its control flow they stand. One bound twice, declared
/// `global` by a function or exposed to a later `import *` holds what cannot
/// be told.
pub fn module_names(root: Syn<'_>) -> HashMap<String, Holds> {
    let source = root.file.source;
    let has_walrus = holds(source, WALRUS);
    let is_read = |node: &Syn<'_>| {
        !node.one_of(&COMPREHENSIONS)
            && !node.is(py::LAMBDA)
            && (has_walrus || !node.one_of(&VALUES))
    };
    let mut names: HashMap<String, Holds> = HashMap::new();
    let mut bound_at: HashMap<String, usize> = HashMap::new();
    let mut last_star = None;
    let mut pending = vec![root];
    while let Some(node) = pending.pop() {
        for target in binding_targets(node) {
            let Some(held) = held_by(node) else {
                break;
            };
            let is_whole = target.is(py::IDENTIFIER);
            let found = if is_whole { held } else { Holds::Unknown };
            for name in pattern_names(target) {
                let name = name.text().into_owned();
                if name.is_empty() {
                    continue;
                }
                let known = names.get(&name);
                let is_same =
                    known.is_none_or(|known| *known == Holds::Package && found == Holds::Package);
                let found = if is_same {
                    found.clone()
                } else {
                    Holds::Unknown
                };
                names.insert(name.clone(), found);
                bound_at.insert(name, node.start());
            }
        }
        if is_star_import(node) {
            last_star = last_star.max(Some(node.start()));
        }
        if !node.one_of(&DEFINITIONS) {
            pending.extend(node.named().into_iter().filter(is_read));
        }
    }
    for (name, at) in bound_at {
        if last_star.is_some_and(|star| at < star) {
            names.insert(name, Holds::Unknown);
        }
    }
    if holds(source, GLOBAL) {
        let declared = declared_global(root).into_iter();
        let declared = declared.filter(|name| !name.is_empty());
        names.extend(declared.map(|name| (name, Holds::Unknown)));
    }
    names
}

/// `_module_level_alias_target`, of every name at once: what each name that
/// the module's own statements assign is another name of, by the last of them;
/// None for one that holds anything else.
pub fn module_aliases(root: Syn<'_>) -> HashMap<String, Option<String>> {
    let mut aliases = HashMap::new();
    for statement in root.children() {
        let first = statement.is(py::EXPRESSION_STATEMENT);
        let first = first.then(|| statement.children().into_iter().next());
        let mut assignment = first.flatten();
        while let Some(made) = assignment.filter(|made| made.is(py::ASSIGNMENT)) {
            add_alias(made, &mut aliases);
            assignment = made.field(py::FIELD_RIGHT);
        }
    }
    aliases
}

/// `_rebound_alias`.
fn add_alias(assignment: Syn<'_>, aliases: &mut HashMap<String, Option<String>>) {
    let Some(left) = assignment.field(py::FIELD_LEFT) else {
        return;
    };
    if left.one_of(&UNPACKED) {
        for (name, held) in aliases.iter_mut() {
            if target_binds(left, name) {
                *held = None;
            }
        }
        return;
    }
    if !left.is(py::IDENTIFIER) {
        return;
    }
    let mut value = assignment.field(py::FIELD_RIGHT);
    while let Some(chained) = value.filter(|value| value.is(py::ASSIGNMENT)) {
        value = chained.field(py::FIELD_RIGHT);
    }
    let value = value.filter(|value| value.one_of(&NAMES));
    let named = value.map(|value| value.text().into_owned());
    aliases.insert(left.text().into_owned(), named);
}
