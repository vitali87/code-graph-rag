//! What a receiver's name means at a call, as the lookups of a generic
//! receiver and of an element read it (`receiver_scopes.py`): the caller's
//! parameters, the locals that hide or rewrite them, and the type parameters
//! no class stands behind. They read types as they are written, for every
//! language alike.

use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use tree_sitter::Node;

use super::file::File;
use super::nodes::from_the_end;
use crate::engine::go::calls::view::is_identifier;
use crate::engine::go::extract::{named_children, text};
use crate::engine::ignore::python_str::{is_space, strip};
use crate::engine::js_ts::extract::{kind_in, same};
use crate::engine::js_ts::syntax as sx;

/// A callable of its own, whose body is another caller's.
pub(super) const METHODS: [&str; 3] = [
    sx::METHOD_DEFINITION,
    sx::FUNCTION_SIGNATURE,
    sx::METHOD_SIGNATURE,
];
const CLOSURES: [&str; 2] = [sx::ARROW_FUNCTION, sx::FUNCTION_EXPRESSION];
/// What ends the names declared in it.
const BLOCKS: [&str; 4] = [
    sx::STATEMENT_BLOCK,
    sx::IF_STATEMENT,
    sx::FOR_STATEMENT,
    sx::FOR_IN_STATEMENT,
];
/// Whatever these hold runs when they do.
const SEQUENTIAL: [&str; 4] = [
    sx::STATEMENT_BLOCK,
    sx::EXPRESSION_STATEMENT,
    sx::LEXICAL_DECLARATION,
    sx::VARIABLE_DECLARATION,
];
const BORROW: char = '&';
const BORROWED_FOR: char = '\'';
const MUTABLY: &str = "mut";
const COMMA: char = ',';

/// `receiver_scopes.text`: a node's text without the space around it.
pub(super) fn written(node: Option<Node<'_>>, source: &[u8]) -> String {
    node.map_or_else(String::new, |node| strip(&text(node, source)).to_owned())
}

/// A character `\w` reads.
pub(super) fn is_word(character: char) -> bool {
    character == '_' || character.is_alphanumeric()
}

/// The name a text starts with (`receiver_scopes.NAME`).
fn leading_name(written: &str) -> Option<&str> {
    written
        .starts_with(|first: char| first == '_' || first.is_ascii_alphabetic())
        .then(|| {
            let end = written.find(|character| !is_word(character));
            &written[..end.unwrap_or(written.len())]
        })
}

pub(super) fn is_name(written: &str) -> bool {
    leading_name(written) == Some(written)
}

/// `type_text`: a type as written, without what introduces it. Rust's
/// borrows are read in every language.
pub(super) fn type_text(written: &str) -> &str {
    let named = written
        .trim_start_matches([':', '*', ' '])
        .trim_matches(['\'', '"']);
    named.strip_prefix(BORROW).map_or(named, |borrowed| {
        let held = borrowed
            .strip_prefix(BORROWED_FOR)
            .and_then(|lifetime| after_word(lifetime, |word| !word.is_empty()))
            .unwrap_or(borrowed);
        after_word(held, |word| word == MUTABLY).unwrap_or(held)
    })
}

/// What follows a leading word and the space after it.
fn after_word(written: &str, is_wanted: impl Fn(&str) -> bool) -> Option<&str> {
    let end = written.find(|character| !is_word(character))?;
    let (word, rest) = written.split_at(end);
    let after = rest.trim_start_matches(is_space);
    (is_wanted(word) && after.len() < rest.len()).then_some(after)
}

/// A generic name and the plain names it is applied to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Applied {
    pub name: String,
    pub arguments: Vec<String>,
}

/// `receiver_scopes.applied`: the name, the arguments and the text of each
/// `Name<A, B>` and `Name[A, B]` in a text. A nested argument list cannot be
/// matched with the declaration's parameters.
fn applications(written: &str) -> Vec<(&str, &str, &str)> {
    let mut brackets = written
        .char_indices()
        .filter(|(_, character)| matches!(character, '<' | '>' | '[' | ']'));
    let is_named = |character: char| is_word(character) || character == '.';
    let mut found = Vec::new();
    let mut from = 0;
    // Consecutive brackets, those Python's split pairs: the first with the
    // second, the third with the fourth.
    while let (Some((open, opener)), Some((close, closer))) = (brackets.next(), brackets.next()) {
        let before = &written[from..open];
        let start = before
            .char_indices()
            .rev()
            .find(|(_, character)| !is_named(*character))
            .map_or(from, |(at, character)| from + at + character.len_utf8());
        let (name, arguments) = (&written[start..open], &written[open + 1..close]);
        let is_plain =
            |character: char| is_named(character) || character == COMMA || is_space(character);
        if !name.is_empty()
            && !arguments.is_empty()
            && matches!((opener, closer), ('<', '>') | ('[', ']'))
            && arguments.chars().all(is_plain)
        {
            found.push((name, arguments, &written[start..=close]));
        }
        from = close + 1;
    }
    found
}

/// The type a text is, when that is a generic applied to plain names.
pub(super) fn applied(written: &str) -> Option<Applied> {
    let token = type_text(written);
    let (name, arguments, whole) = applications(token).into_iter().next()?;
    let arguments: Vec<String> = arguments
        .split(COMMA)
        .map(|argument| strip(argument).to_owned())
        .collect();
    (whole == token && arguments.iter().all(|argument| !argument.is_empty())).then(|| Applied {
        name: name.to_owned(),
        arguments,
    })
}

/// Every such type in a text.
pub(super) fn all_applied(written: &str) -> Vec<Applied> {
    applications(written)
        .into_iter()
        .filter_map(|(_, _, whole)| applied(whole))
        .collect()
}

/// `type_parameters`: those a class or a function declares.
pub(super) fn type_parameters(node: Node<'_>, source: &[u8]) -> Vec<String> {
    let declared = node
        .child_by_field_name(sx::FIELD_TYPE_PARAMETERS)
        .or_else(|| {
            named_children(node)
                .into_iter()
                .find(|child| child.kind() == sx::TYPE_PARAMETERS)
        });
    declared
        .into_iter()
        .flat_map(named_children)
        .filter_map(|parameter| leading_name(&written(Some(parameter), source)).map(str::to_owned))
        .collect()
}

/// `visible_type_parameters`: those a caller reads, its class's among them:
/// no class of the project is meant by such a name. A node's are worked out
/// once, for a file's callers have most of what is around them in common.
pub(super) fn visible_type_parameters<'t>(
    file: &File<'t>,
    caller: Node<'t>,
) -> Rc<HashSet<String>> {
    let mut known = file.type_parameters.borrow_mut();
    let mut unread = Vec::new();
    let mut visible: Rc<HashSet<String>> = Rc::default();
    let mut current = Some(caller);
    while let Some(here) = current {
        if let Some(found) = known.get(&here.id()) {
            visible = Rc::clone(found);
            break;
        }
        unread.push(here);
        current = file.parent(here);
    }
    for node in unread.into_iter().rev() {
        let own = type_parameters(node, file.source);
        if !own.is_empty() {
            visible = Rc::new(visible.iter().cloned().chain(own).collect());
        }
        known.insert(node.id(), Rc::clone(&visible));
    }
    visible
}

/// `typed_params`: the caller's parameters written with a type.
pub(super) fn typed_parameters(caller: Node<'_>, source: &[u8]) -> Vec<(String, String)> {
    let parameters = named_children(caller)
        .into_iter()
        .find(|child| child.kind() == sx::FORMAL_PARAMETERS);
    parameters
        .into_iter()
        .flat_map(named_children)
        .filter_map(|parameter| {
            let name = parameter
                .child_by_field_name(sx::FIELD_NAME)
                .or_else(|| parameter.child_by_field_name(sx::FIELD_PATTERN))?;
            let annotation = written(parameter.child_by_field_name(sx::FIELD_TYPE), source);
            (!annotation.is_empty()).then(|| {
                (
                    written(Some(name), source),
                    type_text(&annotation).to_owned(),
                )
            })
        })
        .collect()
}

/// One write to a name of a caller, from `start` on. `end` is where its
/// variable ends, `sure` how far the write holds for certain: past the
/// branch it stands in, it may not have run. A closure's parameter, which
/// has no node, holds nothing known.
#[derive(Debug, Clone)]
pub(super) struct Local<'t> {
    pub name: String,
    pub node: Option<Node<'t>>,
    pub start: usize,
    pub end: usize,
    pub sure: usize,
}

/// Something that holds between two bytes.
pub(super) trait Placed {
    fn holds_at(&self, at: usize) -> bool;
}

impl Placed for Local<'_> {
    fn holds_at(&self, at: usize) -> bool {
        self.start <= at && at < self.end
    }
}

/// `visible`: the last of them that holds at a byte.
pub(super) fn visible<T: Placed>(held: &[T], at: usize) -> Option<&T> {
    held.iter().rev().find(|one| one.holds_at(at))
}

/// `caller_locals`: what a caller's own code binds, in source order, an
/// assignment lasting as long as the variable it writes.
pub(super) fn caller_locals<'t>(file: &File<'t>, body: Node<'t>) -> Vec<Local<'t>> {
    let mut found: Vec<Local<'t>> = Vec::new();
    let mut scopes: HashMap<String, Vec<Local<'t>>> = HashMap::new();
    let mut waiting = vec![(body, body.end_byte(), body.end_byte())];
    while let Some((node, mut end, mut sure)) = waiting.pop() {
        let mut locals = Vec::new();
        locals.extend(local_written(file, node, end, sure, body.end_byte()));
        if kind_in(node, &METHODS) || node.kind() == sx::FUNCTION_DECLARATION {
            continue;
        }
        if kind_in(node, &CLOSURES) {
            locals.extend(closure_parameters(node, file.source));
            end = node.end_byte();
            sure = end;
        } else if kind_in(node, &BLOCKS) {
            end = node.end_byte();
        }
        for mut local in locals {
            let held = scopes.entry(local.name.clone()).or_default();
            let assigns = local
                .node
                .is_some_and(|node| node.kind() == sx::ASSIGNMENT_EXPRESSION);
            if assigns {
                local.end = visible(held, local.start).map_or(local.end, |declared| declared.end);
            }
            held.push(local.clone());
            found.push(local);
        }
        let is_always = kind_in(node, &SEQUENTIAL) || same(node, body);
        waiting.extend(named_children(node).into_iter().rev().map(|child| {
            let sure = if is_always {
                sure
            } else {
                sure.min(child.end_byte())
            };
            (child, end, sure)
        }));
    }
    found
}

/// `_written`: the plain name a declaration or an assignment writes. An
/// assignment ends where the body does: only the writes before it say where
/// its name ends. `var` belongs to the function, not to its block.
fn local_written<'t>(
    file: &File<'t>,
    node: Node<'t>,
    end: usize,
    sure: usize,
    whole: usize,
) -> Option<Local<'t>> {
    let assigns = node.kind() == sx::ASSIGNMENT_EXPRESSION;
    if !assigns && node.kind() != sx::VARIABLE_DECLARATOR {
        return None;
    }
    let target = [sx::FIELD_NAME, sx::FIELD_LEFT]
        .iter()
        .find_map(|field| node.child_by_field_name(field));
    let name = written(target, file.source);
    if !is_identifier(&name) {
        return None;
    }
    let is_var = || {
        file.parent(node)
            .is_some_and(|parent| parent.kind() == sx::VARIABLE_DECLARATION)
    };
    let (end, sure) = if assigns || is_var() {
        (whole, sure)
    } else {
        (end, end)
    };
    Some(Local {
        name,
        node: Some(node),
        start: node.end_byte(),
        end,
        sure,
    })
}

fn closure_parameters<'t>(closure: Node<'t>, source: &[u8]) -> Vec<Local<'t>> {
    let parameters = closure
        .child_by_field_name(sx::FIELD_PARAMETERS)
        .or_else(|| closure.child_by_field_name(sx::FIELD_PARAMETER));
    let end = closure.end_byte();
    parameters
        .into_iter()
        .flat_map(|parameters| identifiers(parameters, source))
        .map(|name| Local {
            name,
            node: None,
            start: closure.start_byte(),
            end,
            sure: end,
        })
        .collect()
}

/// `_identifiers`: every name a parameter list holds, in the defaults too.
fn identifiers(parameters: Node<'_>, source: &[u8]) -> Vec<String> {
    let is_name = |node: &Node<'_>| {
        node.kind() == sx::IDENTIFIER || (same(*node, parameters) && node.child_count() == 0)
    };
    from_the_end(parameters)
        .filter(|node| node.is_named())
        .filter(is_name)
        .map(|node| written(Some(node), source))
        .collect()
}

/// A caller's parameters written with a type, what its body binds by name,
/// and the type parameters it reads.
pub(super) struct CallerScope<'t> {
    pub parameters: HashMap<String, String>,
    pub locals: HashMap<String, Vec<Local<'t>>>,
    pub hidden: Rc<HashSet<String>>,
}

impl<'t> CallerScope<'t> {
    pub fn new(file: &File<'t>, caller: Node<'t>) -> CallerScope<'t> {
        let mut locals: HashMap<String, Vec<Local<'t>>> = HashMap::new();
        let body = caller.child_by_field_name(sx::FIELD_BODY);
        for local in body.into_iter().flat_map(|body| caller_locals(file, body)) {
            locals.entry(local.name.clone()).or_default().push(local);
        }
        CallerScope {
            parameters: typed_parameters(caller, file.source).into_iter().collect(),
            locals,
            hidden: visible_type_parameters(file, caller),
        }
    }
}
