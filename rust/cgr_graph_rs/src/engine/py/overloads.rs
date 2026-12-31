//! `typing.overload` stubs, folded into the implementation that follows them
//! (`folded_overload_stubs` in `codebase_rag/parsers/py/overloads.py`, issue
//! #2590): a stub is no definition of its own where an implementation follows
//! it in its block.
//!
//! A decorator is typing's `overload` only while the typing import that gave
//! its spelling is surely still what its first name (`overload`, an alias, or
//! the `t` of `t.overload`) is bound to where the stub is defined. Each scope
//! is read in statement order, and anything else that binds the name rebinds
//! it from there on. Which clause of a compound statement runs is unknown, so
//! a name it binds stays typing's only when every binding there is typing's.
//! A class body runs where it is defined; a def's body runs when the def is
//! called, when any binding its enclosing scopes make anywhere may be in
//! force. A name some body declares `global` or `nonlocal` and rebinds spells
//! no stub.

use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use tree_sitter::Node;

use super::syntax as py;
use crate::engine::go::extract::{named_children, text};
use crate::engine::ignore::python_str::split;

/// The decorator and the modules that hold it (`cs.PY_OVERLOAD`,
/// `cs.PY_OVERLOAD_MODULES`).
const OVERLOAD: &str = "overload";
const OVERLOAD_MODULES: [&str; 2] = ["typing", "typing_extensions"];
const DOT: char = '.';

/// The shapes a target unpacks through to the names it binds
/// (`_TARGET_PATTERNS`).
const TARGET_PATTERNS: [&str; 9] = [
    py::PATTERN_LIST,
    py::TUPLE_PATTERN,
    py::LIST_PATTERN,
    py::LIST_SPLAT_PATTERN,
    py::TUPLE,
    py::LIST,
    py::PARENTHESIZED_EXPRESSION,
    py::LIST_SPLAT,
    py::EXPRESSION_LIST,
];
/// Nodes whose `left` field is the target they bind (`_LEFT_BINDERS`).
const LEFT_BINDERS: [&str; 3] = [py::ASSIGNMENT, py::AUGMENTED_ASSIGNMENT, py::FOR_STATEMENT];
/// Nodes whose `name` field is the one name they bind (`_NAME_BINDERS`).
const NAME_BINDERS: [&str; 3] = [
    py::NAMED_EXPRESSION,
    py::FUNCTION_DEFINITION,
    py::CLASS_DEFINITION,
];
/// Nodes every named child of which is a target (`_LIST_BINDERS`).
const LIST_BINDERS: [&str; 2] = [py::AS_PATTERN_TARGET, py::DELETE_STATEMENT];
/// A bare name under these is a `case` capture (`_CAPTURE_PARENTS`).
const CAPTURE_PARENTS: [&str; 2] = [py::CASE_PATTERN, py::KEYWORD_PATTERN];
const IMPORTS: [&str; 2] = [py::IMPORT_STATEMENT, py::IMPORT_FROM_STATEMENT];
/// A def's or a class's body is a scope of its own (`_OWN_SCOPES`).
const OWN_SCOPES: [&str; 3] = [
    py::FUNCTION_DEFINITION,
    py::CLASS_DEFINITION,
    py::DECORATED_DEFINITION,
];
/// Every other statement and clause that holds blocks binds in the scope it
/// sits in (`_SAME_SCOPE_COMPOUNDS`).
const SAME_SCOPE_COMPOUNDS: [&str; 11] = [
    py::IF_STATEMENT,
    py::ELIF_CLAUSE,
    py::ELSE_CLAUSE,
    py::TRY_STATEMENT,
    py::EXCEPT_CLAUSE,
    py::FINALLY_CLAUSE,
    py::WITH_STATEMENT,
    py::FOR_STATEMENT,
    py::WHILE_STATEMENT,
    py::MATCH_STATEMENT,
    py::CASE_CLAUSE,
];
const SHARED_DECLARATIONS: [&str; 2] = [py::GLOBAL_STATEMENT, py::NONLOCAL_STATEMENT];

/// A name a statement binds, and the spelling of typing's `overload` it gives
/// from then on, empty for none.
type Bound = (String, String);
/// The bindings of root names in force where a block starts.
type Force = HashMap<String, String>;
/// The root names' bindings the enclosing scopes make anywhere: what a def's
/// body may see when it is called at last (`_Late`).
type Late = Rc<Vec<Bound>>;

/// The start bytes of the stub `function_definition`s an implementation owns.
pub fn folded(root: Node<'_>, source: &[u8]) -> HashSet<usize> {
    // No import can bind typing's `overload` that does not spell it, or a
    // star, whose stub does.
    if !holds(source, OVERLOAD.as_bytes()) {
        return HashSet::new();
    }
    let stubs = overload_stubs(root, source);
    if stubs.is_empty() {
        return HashSet::new();
    }
    let mut folded = HashSet::new();
    for block in blocks(root) {
        fold_block(block, source, &stubs, &mut folded);
    }
    folded
}

fn holds(source: &[u8], word: &[u8]) -> bool {
    source.windows(word.len()).any(|window| window == word)
}

/// `_folded_in`: walked backwards, so whether a plain def of a stub's name
/// follows is known on reaching the stub.
fn fold_block(block: Node<'_>, source: &[u8], stubs: &HashSet<usize>, out: &mut HashSet<usize>) {
    let mut implemented = HashSet::new();
    for statement in named_children(block).into_iter().rev() {
        let Some(function) = function_of(statement) else {
            continue;
        };
        let Some(name) = name_of(function, source) else {
            continue;
        };
        if !stubs.contains(&statement.start_byte()) {
            implemented.insert(name);
        } else if implemented.contains(&name) {
            out.insert(function.start_byte());
        }
    }
}

/// `_blocks`: the module and every statement block under it.
fn blocks(root: Node<'_>) -> Vec<Node<'_>> {
    let mut found = Vec::new();
    let mut pending = vec![root];
    while let Some(node) = pending.pop() {
        if [py::MODULE, py::BLOCK].contains(&node.kind()) {
            found.push(node);
        }
        pending.extend(
            named_children(node)
                .into_iter()
                .filter(|child| holds_blocks(*child)),
        );
    }
    found
}

/// Whether a node is one `cs.PY_STATEMENT_CONTAINERS` names.
fn holds_blocks(node: Node<'_>) -> bool {
    node.kind() == py::BLOCK
        || OWN_SCOPES.contains(&node.kind())
        || SAME_SCOPE_COMPOUNDS.contains(&node.kind())
}

/// `_blocks_in`: the blocks directly under a compound statement, through its
/// clauses.
fn blocks_in(statement: Node<'_>) -> Vec<Node<'_>> {
    let mut found = Vec::new();
    let mut pending = vec![statement];
    while let Some(node) = pending.pop() {
        for child in named_children(node) {
            if child.kind() == py::BLOCK {
                found.push(child);
            } else if holds_blocks(child) {
                pending.push(child);
            }
        }
    }
    found
}

fn function_of(statement: Node<'_>) -> Option<Node<'_>> {
    let inner = (statement.kind() == py::DECORATED_DEFINITION)
        .then(|| statement.child_by_field_name(py::FIELD_DEFINITION))
        .flatten()
        .unwrap_or(statement);
    (inner.kind() == py::FUNCTION_DEFINITION).then_some(inner)
}

fn name_of(definition: Node<'_>, source: &[u8]) -> Option<String> {
    definition
        .child_by_field_name(py::FIELD_NAME)
        .map(|name| text(name, source))
}

/// The part of a spelling before its first dot.
fn first_name(spelling: &str) -> &str {
    spelling
        .split_once(DOT)
        .map_or(spelling, |(first, _)| first)
}

/// What the scan of a module's stubs reads with.
struct Scan<'s> {
    source: &'s [u8],
    /// The first name of every spelling a typing import gives.
    roots: HashSet<String>,
    /// Where each whole word of the source spelled as a root name starts,
    /// sorted: only syntax that spans one can bind it.
    hits: Vec<usize>,
}

/// `_overload_stubs`: the start bytes of the statements typing's `overload`
/// decorates.
fn overload_stubs(root: Node<'_>, source: &[u8]) -> HashSet<usize> {
    let mut spellings = HashSet::new();
    for block in blocks(root) {
        for statement in named_children(block) {
            let bindings = import_bindings(statement, source);
            spellings.extend(bindings.into_iter().map(|(_, spelling)| spelling));
        }
    }
    spellings.remove("");
    if spellings.is_empty() {
        return HashSet::new();
    }
    let roots: HashSet<String> = spellings
        .iter()
        .map(|spelling| first_name(spelling).to_owned())
        .collect();
    let hits = whole_words(source, &roots);
    let scan = Scan {
        source,
        roots,
        hits,
    };
    let shared = scan.rebound_through_declarations(root);
    spellings.retain(|spelling| !shared.contains(first_name(spelling)));
    let mut stubs = HashSet::new();
    let mut pending = vec![(root, Force::new(), Rc::new(scan.scope_late(root)))];
    while let Some((block, mut force, late)) = pending.pop() {
        for statement in named_children(block) {
            if scan.is_stub(statement, &spellings, &force) {
                stubs.insert(statement.start_byte());
            }
            scan.step(statement, &mut force, &late, &mut pending);
        }
    }
    stubs
}

/// `_root_words`: where each whole word of `source` that is one of `roots`
/// starts, sorted.
fn whole_words(source: &[u8], roots: &HashSet<String>) -> Vec<usize> {
    let is_word =
        |byte: Option<&u8>| byte.is_some_and(|byte| byte.is_ascii_alphanumeric() || *byte == b'_');
    let mut hits = Vec::new();
    for word in roots.iter().map(String::as_bytes) {
        let windows = source.windows(word.len()).enumerate();
        hits.extend(
            windows
                .filter(|(_, window)| *window == word)
                .map(|(at, _)| at)
                .filter(|&at| {
                    let before = at.checked_sub(1).and_then(|before| source.get(before));
                    !is_word(before) && !is_word(source.get(at + word.len()))
                }),
        );
    }
    hits.sort_unstable();
    hits.dedup();
    hits
}

impl Scan<'_> {
    fn spans_word(&self, node: Node<'_>) -> bool {
        let at = self.hits.partition_point(|hit| *hit < node.start_byte());
        self.hits.get(at).is_some_and(|hit| *hit < node.end_byte())
    }

    /// `_step`: moves `force` past `statement`, and adds the blocks under it,
    /// each with the bindings in force where it starts.
    fn step<'t>(
        &self,
        statement: Node<'t>,
        force: &mut Force,
        late: &Late,
        pending: &mut Vec<(Node<'t>, Force, Late)>,
    ) {
        let same_scope = SAME_SCOPE_COMPOUNDS.contains(&statement.kind());
        if same_scope {
            // Any of its clauses may run, and a loop's body again, so each of
            // its blocks and every statement after may see any binding in it.
            self.merge(force, &self.scope_bindings(statement));
        }
        if holds_blocks(statement) {
            let is_def = function_of(statement).is_some();
            for block in blocks_in(statement) {
                let mut start = force.clone();
                let mut seen = Rc::clone(late);
                if is_def {
                    self.merge(&mut start, late);
                    let own = self.scope_late(block);
                    if !own.is_empty() {
                        seen = Rc::new(late.iter().cloned().chain(own).collect());
                    }
                }
                pending.push((block, start, seen));
            }
        }
        if !same_scope {
            // It surely runs: a name it binds is what its last binding gives.
            for (name, spelling) in self.bindings(statement) {
                if self.roots.contains(&name) {
                    force.insert(name, spelling);
                }
            }
        }
    }

    /// `_scope_late`: every binding of a root name the scope whose body is
    /// `block` makes anywhere.
    fn scope_late(&self, block: Node<'_>) -> Vec<Bound> {
        named_children(block)
            .into_iter()
            .flat_map(|statement| self.scope_bindings(statement))
            .filter(|(name, _)| self.roots.contains(name))
            .collect()
    }

    /// `_rebound_through_declarations`: the root names some function or class
    /// body declares `global` or `nonlocal` and binds to something else than
    /// typing's, which each run of it may do.
    fn rebound_through_declarations(&self, root: Node<'_>) -> HashSet<String> {
        let mut rebound = HashSet::new();
        for definition in definitions(root) {
            for block in named_children(definition) {
                if block.kind() != py::BLOCK || !self.spans_word(block) {
                    continue;
                }
                let statements: Vec<Node<'_>> = named_children(block)
                    .into_iter()
                    .filter(|statement| self.spans_word(*statement))
                    .flat_map(|statement| self.scope_statements(statement))
                    .collect();
                let declared: HashSet<String> = statements
                    .iter()
                    .filter(|statement| SHARED_DECLARATIONS.contains(&statement.kind()))
                    .flat_map(|statement| named_children(*statement))
                    .map(|name| text(name, self.source))
                    .collect();
                if declared.is_empty() {
                    continue;
                }
                let bound = statements.iter().flat_map(|node| self.bindings(*node));
                rebound.extend(
                    bound
                        .filter(|(name, spelling)| spelling.is_empty() && declared.contains(name))
                        .map(|(name, _)| name),
                );
            }
        }
        rebound
    }

    /// `_merge`: takes in bindings that each may or may not be made. A name
    /// keeps a spelling only when the binding before them, if any, and every
    /// one of them agree on it.
    fn merge(&self, force: &mut Force, bindings: &[Bound]) {
        let mut meanings: HashMap<&str, HashSet<&str>> = HashMap::new();
        for (name, spelling) in bindings {
            if self.roots.contains(name) {
                meanings.entry(name).or_default().insert(spelling);
            }
        }
        for (name, spellings) in meanings {
            let before = force.get(name).map(String::as_str);
            let mut agreed = spellings.into_iter().chain(before);
            let first = agreed.next().unwrap_or_default().to_owned();
            let certain = agreed.all(|spelling| spelling == first);
            force.insert(name.to_owned(), if certain { first } else { String::new() });
        }
    }

    /// `_scope_bindings`: every binding `statement` makes in its scope, in its
    /// clauses' blocks at any depth too.
    fn scope_bindings(&self, statement: Node<'_>) -> Vec<Bound> {
        let statements = self.scope_statements(statement).into_iter();
        statements.flat_map(|node| self.bindings(node)).collect()
    }

    /// `_scope_statements`: `statement` and those in its clauses' blocks, all
    /// running in its scope. One with no root name in it can bind none, but
    /// an import, which may be typing's star.
    fn scope_statements<'t>(&self, statement: Node<'t>) -> Vec<Node<'t>> {
        let mut found = Vec::new();
        let mut pending = vec![statement];
        while let Some(node) = pending.pop() {
            found.push(node);
            if SAME_SCOPE_COMPOUNDS.contains(&node.kind()) {
                let inner = blocks_in(node).into_iter().flat_map(named_children);
                pending
                    .extend(inner.filter(|inner| {
                        IMPORTS.contains(&inner.kind()) || self.spans_word(*inner)
                    }));
            }
        }
        found
    }

    /// `_bindings`: the names `statement`'s own syntax binds in its scope.
    fn bindings(&self, statement: Node<'_>) -> Vec<Bound> {
        if IMPORTS.contains(&statement.kind()) {
            return import_bindings(statement, self.source);
        }
        let mut names = Vec::new();
        let mut pending = Vec::new();
        if self.spans_word(statement) {
            pending.push(statement);
        }
        while let Some(node) = pending.pop() {
            self.bound_here(node, &mut names);
            pending.extend(
                named_children(node)
                    .into_iter()
                    .filter(|child| child.kind() != py::BLOCK && self.spans_word(*child)),
            );
        }
        names
            .into_iter()
            .map(|name| (name, String::new()))
            .collect()
    }

    /// `_bound_here`: the names `node` itself binds.
    fn bound_here(&self, node: Node<'_>, names: &mut Vec<String>) {
        let kind = node.kind();
        if LEFT_BINDERS.contains(&kind) {
            self.target_names(node.child_by_field_name(py::FIELD_LEFT), names);
        } else if NAME_BINDERS.contains(&kind) {
            names.extend(name_of(node, self.source));
        } else if LIST_BINDERS.contains(&kind) {
            for target in named_children(node) {
                self.target_names(Some(target), names);
            }
        } else if kind == py::TYPE_ALIAS_STATEMENT {
            // `type X[T] = ...` binds `X`.
            let mut alias = node.child_by_field_name(py::FIELD_LEFT);
            while let Some(inner) = alias.filter(|inner| inner.kind() != py::IDENTIFIER) {
                alias = inner.named_child(0);
            }
            names.extend(alias.map(|name| text(name, self.source)));
        } else {
            self.captures(node, names);
        }
    }

    /// `_target_names`: the names a target binds, unpacked to any depth.
    fn target_names(&self, target: Option<Node<'_>>, names: &mut Vec<String>) {
        let mut pending: Vec<Node<'_>> = target.into_iter().collect();
        while let Some(node) = pending.pop() {
            if node.kind() == py::IDENTIFIER {
                names.push(text(node, self.source));
            } else if TARGET_PATTERNS.contains(&node.kind()) {
                pending.extend(named_children(node));
            }
        }
    }

    /// `_captures`: the names a `case` pattern captures, and the one a
    /// `... as x` binds.
    fn captures(&self, node: Node<'_>, names: &mut Vec<String>) {
        if node.kind() == py::DOTTED_NAME {
            let captures = |parent: Node<'_>| CAPTURE_PARENTS.contains(&parent.kind());
            if node.named_child_count() == 1 && node.parent().is_some_and(captures) {
                names.push(text(node, self.source));
            }
            return;
        }
        // An `as_pattern`'s first child is what it matches, never a name.
        let matched = match node.kind() {
            py::SPLAT_PATTERN => 0,
            py::AS_PATTERN => 1,
            _ => return,
        };
        let children = named_children(node).into_iter().skip(matched);
        let captured = children.filter(|child| child.kind() == py::IDENTIFIER);
        names.extend(captured.map(|child| text(child, self.source)));
    }

    /// `_is_stub`: whether a decorator of `statement` spells typing's
    /// `overload`, which nothing has rebound by the time it runs.
    fn is_stub(&self, statement: Node<'_>, spellings: &HashSet<String>, force: &Force) -> bool {
        if statement.kind() != py::DECORATED_DEFINITION {
            return false;
        }
        named_children(statement)
            .into_iter()
            .filter(|child| child.kind() == py::DECORATOR)
            .filter_map(|decorator| decorator.named_child(0))
            .any(|expression| {
                let spelling: String = split(&text(expression, self.source)).collect();
                spellings.contains(&spelling)
                    && force
                        .get(first_name(&spelling))
                        .is_none_or(|bound| *bound == spelling)
            })
    }
}

/// Every function and class definition, by way of the statements that hold
/// blocks (the parents of `_blocks`).
fn definitions(root: Node<'_>) -> Vec<Node<'_>> {
    let mut found = Vec::new();
    let mut pending = vec![root];
    while let Some(node) = pending.pop() {
        if [py::FUNCTION_DEFINITION, py::CLASS_DEFINITION].contains(&node.kind()) {
            found.push(node);
        }
        pending.extend(
            named_children(node)
                .into_iter()
                .filter(|child| holds_blocks(*child)),
        );
    }
    found
}

/// `_import_bindings`: the names an import binds, in order; none for any
/// other statement.
fn import_bindings(statement: Node<'_>, source: &[u8]) -> Vec<Bound> {
    match statement.kind() {
        py::IMPORT_STATEMENT => module_import_bindings(statement, source),
        py::IMPORT_FROM_STATEMENT => from_import_bindings(statement, source),
        _ => Vec::new(),
    }
}

/// The names in a statement's `name` fields, each with its alias.
fn imported(statement: Node<'_>, source: &[u8]) -> Vec<(String, Option<String>)> {
    let mut cursor = statement.walk();
    let names: Vec<Node<'_>> = statement
        .children_by_field_name(py::FIELD_NAME, &mut cursor)
        .collect();
    names
        .into_iter()
        .map(|name| {
            if name.kind() == py::ALIASED_IMPORT {
                let alias = name.child_by_field_name(py::FIELD_ALIAS);
                (
                    name_of(name, source).unwrap_or_default(),
                    alias.map(|alias| text(alias, source)),
                )
            } else {
                (text(name, source), None)
            }
        })
        .collect()
}

/// `import typing` gives `typing.overload`, `import typing as t`
/// `t.overload`; `import a.b` binds the package `a`.
fn module_import_bindings(statement: Node<'_>, source: &[u8]) -> Vec<Bound> {
    imported(statement, source)
        .into_iter()
        .map(|(module, alias)| {
            let module = match alias {
                None => first_name(&module).to_owned(),
                Some(_) => module,
            };
            let is_typing = OVERLOAD_MODULES.contains(&module.as_str());
            let name = alias.filter(|alias| !alias.is_empty()).unwrap_or(module);
            let spelling = if is_typing {
                format!("{name}{DOT}{OVERLOAD}")
            } else {
                String::new()
            };
            (name, spelling)
        })
        .collect()
}

/// `from typing import overload [as o]`, or the star that binds it. What
/// another module's star binds cannot be seen, so it binds none here.
fn from_import_bindings(statement: Node<'_>, source: &[u8]) -> Vec<Bound> {
    let module = statement.child_by_field_name(py::FIELD_MODULE_NAME);
    let from_typing =
        module.is_some_and(|module| OVERLOAD_MODULES.contains(&text(module, source).as_str()));
    let mut bindings = Vec::new();
    let star = |child: &Node<'_>| child.kind() == py::WILDCARD_IMPORT;
    if from_typing && named_children(statement).iter().any(star) {
        bindings.push((OVERLOAD.to_owned(), OVERLOAD.to_owned()));
    }
    for (name, alias) in imported(statement, source) {
        let gives = from_typing && name == OVERLOAD;
        let bound = alias.filter(|alias| !alias.is_empty()).unwrap_or(name);
        let spelling = if gives { bound.clone() } else { String::new() };
        bindings.push((bound, spelling));
    }
    bindings
}

#[cfg(test)]
mod tests;
