//! Which `require` a statement that is only `require("./x");` calls, and
//! where it resolves a relative specifier from (`LocalBindings` in
//! `codebase_rag/parsers/js_ts/commonjs_exports.py`, with the parts of its
//! `_Module` it reads, under strict code's block rules).
//!
//! The global `require`, which nothing in the module binds, resolves from
//! the module's own directory (`.`). A binding nothing reassigns whose
//! value a `createRequire` from Node's `module` makes, directly or through
//! such aliases, resolves from the file it was given, when the module spells
//! that file out: `import.meta.url` and `__filename` (its own directory),
//! `import.meta.dirname` and `__dirname` (the parent: a path with no
//! trailing slash reads as a file), a relative `new URL(path,
//! import.meta.url)` (the directory the path names), or
//! `fileURLToPath`/`pathToFileURL` of any of them. Any other loader loads
//! nothing that can be told (None).

use std::collections::{HashMap, HashSet};

use tree_sitter::Node;

use super::extract::kind_in;
use super::syntax as sx;
use crate::engine::go::extract::{named_children, text};

/// Where a relative specifier resolves from when the loader is the
/// module's own (`cs.PATH_CURRENT_DIR`), or its parent's.
pub const CURRENT: &str = ".";
const PARENT: &str = "..";
/// How many `const a = b` aliases a check follows (`_FACTORY_ALIAS_HOPS`).
const HOPS: usize = 8;
const REQUIRE: &str = "require";

const FUNCTIONS: [&str; 6] = [
    sx::FUNCTION_DECLARATION,
    sx::GENERATOR_FUNCTION_DECLARATION,
    sx::FUNCTION_EXPRESSION,
    sx::GENERATOR_FUNCTION,
    sx::ARROW_FUNCTION,
    sx::METHOD_DEFINITION,
];
const ISOLATED_VAR_SCOPES: [&str; 3] = [sx::CLASS_STATIC_BLOCK, sx::INTERNAL_MODULE, sx::MODULE];
const VAR_SCOPE_BOUNDARIES: [&str; 10] = [
    sx::FUNCTION_DECLARATION,
    sx::GENERATOR_FUNCTION_DECLARATION,
    sx::FUNCTION_EXPRESSION,
    sx::GENERATOR_FUNCTION,
    sx::ARROW_FUNCTION,
    sx::METHOD_DEFINITION,
    sx::CLASS_STATIC_BLOCK,
    sx::INTERNAL_MODULE,
    sx::MODULE,
    sx::AMBIENT_DECLARATION,
];
const HOISTED: [&str; 2] = [sx::FUNCTION_DECLARATION, sx::GENERATOR_FUNCTION_DECLARATION];
const NAMED_DECLARATIONS: [&str; 3] = [
    sx::FUNCTION_DECLARATION,
    sx::GENERATOR_FUNCTION_DECLARATION,
    sx::CLASS_DECLARATION,
];
const DECLARATIONS: [&str; 2] = [sx::LEXICAL_DECLARATION, sx::VARIABLE_DECLARATION];
const BLOCKS: [&str; 2] = [sx::STATEMENT_BLOCK, sx::SWITCH_BODY];
const OTHER_SCOPES: [&str; 5] = [
    sx::STATEMENT_BLOCK,
    sx::SWITCH_BODY,
    sx::CATCH_CLAUSE,
    sx::FOR_STATEMENT,
    sx::FOR_IN_STATEMENT,
];
const PATTERNS: [&str; 6] = [
    sx::OBJECT_PATTERN,
    sx::ARRAY_PATTERN,
    sx::PAIR_PATTERN,
    sx::ASSIGNMENT_PATTERN,
    sx::OBJECT_ASSIGNMENT_PATTERN,
    sx::REST_PATTERN,
];
const ASSIGNMENTS: [&str; 2] = [
    sx::ASSIGNMENT_EXPRESSION,
    sx::AUGMENTED_ASSIGNMENT_EXPRESSION,
];
const CAST_WRAPPERS: [&str; 5] = [
    sx::AS_EXPRESSION,
    sx::SATISFIES_EXPRESSION,
    sx::NON_NULL_EXPRESSION,
    sx::PARENTHESIZED_EXPRESSION,
    sx::TYPE_ASSERTION,
];
/// What `import.meta` names a file by, its directory by, and its URL by.
const META_FILE: [&str; 2] = ["url", "filename"];
const META_DIRECTORY: [&str; 1] = ["dirname"];
const META_URL: [&str; 1] = ["url"];
const FILENAME: &str = "__filename";
const DIRNAME: &str = "__dirname";
const URL: &str = "URL";
/// A `new URL()` input that is not a plain relative path
/// (`cs.JS_URL_NON_PATH_CHARACTERS`).
const NON_PATH: [char; 5] = [':', '?', '#', '%', '\\'];
const USE_STRICT: &[u8] = b"use strict";

/// One export of a Node built-in and the specifiers that load it
/// (`_Builtin`).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Builtin {
    specifiers: [&'static str; 2],
    export: &'static str,
}

const CREATE_REQUIRE: Builtin = Builtin {
    specifiers: ["module", "node:module"],
    export: "createRequire",
};
const CONVERTERS: [Builtin; 2] = [
    Builtin {
        specifiers: ["url", "node:url"],
        export: "fileURLToPath",
    },
    Builtin {
        specifiers: ["url", "node:url"],
        export: "pathToFileURL",
    },
];

/// A node's identity across the walks (`_key`).
pub(super) type Key = (usize, usize, u16);
/// A name and the scope that binds it.
type Binding = (String, Key);

pub(super) fn key(node: Node<'_>) -> Key {
    (node.start_byte(), node.end_byte(), node.kind_id())
}

/// `_subtree`: the named nodes from `root` down, in preorder.
pub(super) fn subtree(root: Node<'_>) -> Vec<Node<'_>> {
    let mut found = Vec::new();
    let mut pending = vec![root];
    while let Some(node) = pending.pop() {
        found.push(node);
        let mut next = named_children(node);
        next.reverse();
        pending.extend(next);
    }
    found
}

/// `_cast_free`: the value under parentheses and TypeScript's casts.
pub(super) fn cast_free(node: Option<Node<'_>>) -> Option<Node<'_>> {
    let mut node = node?;
    loop {
        let values: Vec<Node<'_>> = named_children(node)
            .into_iter()
            .filter(|child| child.kind() != sx::COMMENT)
            .collect();
        if values.is_empty() || !kind_in(node, &CAST_WRAPPERS) {
            return Some(node);
        }
        node = if node.kind() == sx::TYPE_ASSERTION {
            values[values.len() - 1]
        } else {
            values[0]
        };
    }
}

/// `_call_arguments`.
fn call_arguments(call: Node<'_>) -> Vec<Node<'_>> {
    call.child_by_field_name(sx::FIELD_ARGUMENTS)
        .map(named_children)
        .unwrap_or_default()
        .into_iter()
        .filter(|argument| argument.kind() != sx::COMMENT)
        .collect()
}

/// `_string_content`: a string literal's first fragment.
pub(super) fn string_content(node: Option<Node<'_>>, source: &[u8]) -> Option<String> {
    let node = node.filter(|node| node.kind() == sx::STRING)?;
    named_children(node)
        .into_iter()
        .find(|child| child.kind() == sx::STRING_FRAGMENT)
        .map(|fragment| text(fragment, source))
}

/// `_pattern_identifiers`: the identifiers a binding pattern binds.
pub fn pattern_identifiers(pattern: Option<Node<'_>>) -> Vec<Node<'_>> {
    let mut found = Vec::new();
    let mut pending: Vec<Node<'_>> = pattern.into_iter().collect();
    while let Some(node) = pending.pop() {
        match node.kind() {
            sx::IDENTIFIER | sx::SHORTHAND_PROPERTY_IDENTIFIER_PATTERN | sx::TYPE_IDENTIFIER => {
                found.push(node);
            }
            sx::ASSIGNMENT_PATTERN | sx::OBJECT_ASSIGNMENT_PATTERN => {
                pending.extend(node.child_by_field_name(sx::FIELD_LEFT));
            }
            sx::PAIR_PATTERN => pending.extend(node.child_by_field_name(sx::FIELD_VALUE)),
            sx::REQUIRED_PARAMETER | sx::OPTIONAL_PARAMETER => {
                pending.extend(node.child_by_field_name(sx::FIELD_PATTERN));
            }
            sx::FORMAL_PARAMETERS | sx::OBJECT_PATTERN | sx::ARRAY_PATTERN | sx::REST_PATTERN => {
                pending.extend(named_children(node));
            }
            _ => {}
        }
    }
    found
}

pub(super) fn pattern_names(pattern: Option<Node<'_>>, source: &[u8], out: &mut Vec<String>) {
    out.extend(
        pattern_identifiers(pattern)
            .into_iter()
            .map(|node| text(node, source))
            .filter(|name| !name.is_empty()),
    );
}

pub(super) fn declarator_names(declaration: Node<'_>, source: &[u8], out: &mut Vec<String>) {
    for declarator in named_children(declaration) {
        if declarator.kind() == sx::VARIABLE_DECLARATOR {
            pattern_names(declarator.child_by_field_name(sx::FIELD_NAME), source, out);
        }
    }
}

/// A block's statements, a `switch` body's cases' included.
fn block_statements(block: Node<'_>) -> Vec<Node<'_>> {
    if block.kind() != sx::SWITCH_BODY {
        return named_children(block);
    }
    let mut statements = Vec::new();
    for case in named_children(block) {
        let mut cursor = case.walk();
        statements.extend(case.children_by_field_name(sx::FIELD_BODY, &mut cursor));
    }
    statements
}

/// `_block_names`.
fn block_names(block: Node<'_>, source: &[u8], out: &mut Vec<String>) {
    for mut statement in block_statements(block) {
        if statement.kind() == sx::EXPORT_STATEMENT {
            statement = statement
                .child_by_field_name(sx::FIELD_DECLARATION)
                .unwrap_or(statement);
        }
        if statement.kind() == sx::LEXICAL_DECLARATION {
            declarator_names(statement, source, out);
        } else if kind_in(statement, &NAMED_DECLARATIONS) {
            pattern_names(statement.child_by_field_name(sx::FIELD_NAME), source, out);
        }
    }
}

/// `_hoisted_var_names`.
fn hoisted_var_names(mut pending: Vec<Node<'_>>, source: &[u8], out: &mut Vec<String>) {
    while let Some(node) = pending.pop() {
        if node.kind() == sx::VARIABLE_DECLARATION {
            declarator_names(node, source, out);
        } else if node.kind() == sx::FOR_IN_STATEMENT && declares_var(node) {
            pattern_names(node.child_by_field_name(sx::FIELD_LEFT), source, out);
        }
        if !kind_in(node, &VAR_SCOPE_BOUNDARIES) {
            pending.extend(named_children(node));
        }
    }
}

/// `_function_scope_names`.
fn function_scope_names(function: Node<'_>, strict: bool, source: &[u8], out: &mut Vec<String>) {
    pattern_names(
        function.child_by_field_name(sx::FIELD_PARAMETER),
        source,
        out,
    );
    pattern_names(
        function.child_by_field_name(sx::FIELD_PARAMETERS),
        source,
        out,
    );
    let Some(body) = function
        .child_by_field_name(sx::FIELD_BODY)
        .filter(|body| body.kind() == sx::STATEMENT_BLOCK)
    else {
        return;
    };
    let mut pending: Vec<(Node<'_>, bool)> = named_children(body)
        .into_iter()
        .map(|node| (node, true))
        .collect();
    while let Some((node, direct)) = pending.pop() {
        if kind_in(node, &HOISTED) {
            if direct || !strict {
                pattern_names(node.child_by_field_name(sx::FIELD_NAME), source, out);
            }
        } else if node.kind() == sx::VARIABLE_DECLARATION {
            declarator_names(node, source, out);
        } else if node.kind() == sx::FOR_IN_STATEMENT && declares_var(node) {
            pattern_names(node.child_by_field_name(sx::FIELD_LEFT), source, out);
        }
        if !kind_in(node, &VAR_SCOPE_BOUNDARIES) {
            pending.extend(named_children(node).into_iter().map(|child| (child, false)));
        }
    }
}

fn declares_var(lp: Node<'_>) -> bool {
    lp.child_by_field_name(sx::FIELD_KIND)
        .is_some_and(|kind| kind.kind() == sx::VAR)
}

/// `_declared_names`: the names `scope` itself binds.
pub(super) fn declared_names(scope: Node<'_>, strict: bool, source: &[u8], out: &mut Vec<String>) {
    match scope.kind() {
        sx::STATEMENT_BLOCK | sx::SWITCH_BODY => block_names(scope, source, out),
        sx::CATCH_CLAUSE => {
            pattern_names(scope.child_by_field_name(sx::FIELD_PARAMETER), source, out)
        }
        sx::FOR_IN_STATEMENT => {
            if scope.child_by_field_name(sx::FIELD_KIND).is_some() {
                pattern_names(scope.child_by_field_name(sx::FIELD_LEFT), source, out);
            }
        }
        sx::FOR_STATEMENT => {
            if let Some(initializer) = scope.child_by_field_name(sx::FIELD_INITIALIZER) {
                declarator_names(initializer, source, out);
            }
        }
        _ if kind_in(scope, &ISOLATED_VAR_SCOPES) => {
            if let Some(body) = scope
                .child_by_field_name(sx::FIELD_BODY)
                .filter(|body| body.kind() == sx::STATEMENT_BLOCK)
            {
                hoisted_var_names(named_children(body), source, out);
            }
        }
        _ => {
            if scope.kind() == sx::FUNCTION_EXPRESSION || scope.kind() == sx::GENERATOR_FUNCTION {
                pattern_names(scope.child_by_field_name(sx::FIELD_NAME), source, out);
            }
            function_scope_names(scope, strict, source, out);
        }
    }
}

/// `_import_local`.
pub(super) fn import_local(part: Node<'_>) -> Option<Node<'_>> {
    if part.kind() == sx::IMPORT_SPECIFIER {
        return part
            .child_by_field_name(sx::FIELD_ALIAS)
            .or_else(|| part.child_by_field_name(sx::FIELD_NAME));
    }
    let parent = part.parent()?;
    (part.kind() == sx::IDENTIFIER
        && matches!(
            parent.kind(),
            sx::IMPORT_CLAUSE | sx::IMPORT_REQUIRE_CLAUSE | sx::NAMESPACE_IMPORT
        ))
    .then_some(part)
}

fn import_statement_names(statement: Node<'_>, source: &[u8], out: &mut Vec<String>) {
    for clause in named_children(statement) {
        if !matches!(clause.kind(), sx::IMPORT_CLAUSE | sx::IMPORT_REQUIRE_CLAUSE) {
            continue;
        }
        for part in subtree(clause) {
            if let Some(local) = import_local(part) {
                let name = text(local, source);
                if !name.is_empty() {
                    out.push(name);
                }
            }
        }
    }
}

/// `_module_names`: what the module's own statements declare or import.
fn module_names(root: Node<'_>, source: &[u8], out: &mut Vec<String>) {
    let mut pending = Vec::new();
    for statement in named_children(root) {
        let mut node = statement;
        if node.kind() == sx::EXPORT_STATEMENT {
            node = node
                .child_by_field_name(sx::FIELD_DECLARATION)
                .unwrap_or(node);
        }
        if node.kind() == sx::IMPORT_STATEMENT {
            import_statement_names(node, source, out);
        } else if kind_in(node, &DECLARATIONS) {
            declarator_names(node, source, out);
        } else if kind_in(node, &NAMED_DECLARATIONS) {
            pattern_names(node.child_by_field_name(sx::FIELD_NAME), source, out);
        } else if !kind_in(node, &VAR_SCOPE_BOUNDARIES) {
            pending.push(node);
        }
    }
    hoisted_var_names(pending, source, out);
}

/// `_has_use_strict`: a directive prologue with `"use strict"`.
fn has_use_strict(body: Option<Node<'_>>, source: &[u8]) -> bool {
    let Some(body) = body else {
        return false;
    };
    for statement in named_children(body) {
        if statement.kind() == sx::COMMENT {
            continue;
        }
        let literal = (statement.kind() == sx::EXPRESSION_STATEMENT)
            .then(|| statement.named_child(0))
            .flatten();
        let Some(literal) = literal.filter(|literal| literal.kind() == sx::STRING) else {
            return false;
        };
        let bytes = &source[literal.byte_range()];
        if bytes.len() >= 2 && &bytes[1..bytes.len() - 1] == USE_STRICT {
            return true;
        }
    }
    false
}

/// `posixpath.normpath` for a relative path.
fn normpath(path: &str) -> String {
    let mut parts: Vec<&str> = Vec::new();
    for part in path.split('/') {
        match part {
            "" | "." => {}
            ".." if parts.last().is_some_and(|last| *last != "..") => {
                parts.pop();
            }
            _ => parts.push(part),
        }
    }
    if parts.is_empty() {
        CURRENT.to_owned()
    } else {
        parts.join("/")
    }
}

/// `posixpath.dirname`.
fn dirname(path: &str) -> &str {
    let head = path.rfind('/').map_or("", |at| &path[..=at]);
    let trimmed = head.trim_end_matches('/');
    if trimmed.is_empty() {
        head
    } else {
        trimmed
    }
}

/// `_relative_url_directory`.
fn relative_url_directory(url: Option<String>) -> Option<String> {
    let url = url?;
    if url.starts_with('/') || url.contains(NON_PATH) {
        return None;
    }
    let basename = url.rsplit('/').next().unwrap_or_default();
    let names_directory = url.ends_with('/') || basename == CURRENT || basename == PARENT;
    let directory = normpath(if names_directory { &url } else { dirname(&url) });
    if directory == CURRENT || directory == PARENT || directory.starts_with("../") {
        Some(directory)
    } else {
        Some(format!("./{directory}"))
    }
}

/// One module's scopes, read once, for the `require` calls it makes
/// (`LocalBindings`).
pub struct LocalBindings<'t> {
    root: Node<'t>,
    source: &'t [u8],
    module_strict: Option<bool>,
    bound: HashMap<Key, HashSet<String>>,
    top_names: Option<HashSet<String>>,
    reassigned: Option<HashSet<Binding>>,
    builtins: HashMap<Builtin, (HashSet<Binding>, HashSet<Binding>)>,
    /// Each scope's declarations of each name, and the value of the one
    /// `const` declarator binding each name, read once per scope: every
    /// `require` call asks again, and a module of many would otherwise
    /// read its statements once per call.
    declared: HashMap<Key, HashMap<String, usize>>,
    const_values: HashMap<Key, HashMap<String, Option<Node<'t>>>>,
    /// Each bound loader's answer, as every call through it gets the same.
    loaders: HashMap<Binding, Option<String>>,
}

impl<'t> LocalBindings<'t> {
    pub fn new(root: Node<'t>, source: &'t [u8]) -> Self {
        LocalBindings {
            root,
            source,
            module_strict: None,
            bound: HashMap::new(),
            top_names: None,
            reassigned: None,
            builtins: HashMap::new(),
            declared: HashMap::new(),
            const_values: HashMap::new(),
            loaders: HashMap::new(),
        }
    }

    fn text(&self, node: Node<'_>) -> String {
        text(node, self.source)
    }

    /// `loader_base`: the directory, relative to the module's own, a loader
    /// named `identifier` resolves a relative specifier from.
    pub fn loader_base(&mut self, identifier: Node<'t>) -> Option<String> {
        let Some(scope) = self.binding_scope(identifier) else {
            return Some(CURRENT.to_owned());
        };
        let binding = (self.text(identifier), key(scope));
        if let Some(known) = self.loaders.get(&binding) {
            return known.clone();
        }
        let base = self.loader(Some(identifier), 0);
        self.loaders.insert(binding, base.clone());
        base
    }

    // ---------------------------------------------------------- the scopes

    /// `_is_strict`.
    fn is_strict(&mut self, scope: Node<'t>) -> bool {
        let root = self.root;
        let module_strict = match self.module_strict {
            Some(strict) => strict,
            None => {
                let es = named_children(root).iter().any(|child| {
                    child.kind() == sx::IMPORT_STATEMENT || child.kind() == sx::EXPORT_STATEMENT
                });
                let strict = es || has_use_strict(Some(root), self.source);
                self.module_strict = Some(strict);
                strict
            }
        };
        if module_strict {
            return true;
        }
        let mut node = Some(scope);
        while let Some(here) = node.filter(|here| here.id() != root.id()) {
            if here.kind() == sx::CLASS_BODY
                || (kind_in(here, &FUNCTIONS)
                    && has_use_strict(here.child_by_field_name(sx::FIELD_BODY), self.source))
            {
                return true;
            }
            node = here.parent();
        }
        false
    }

    /// `_names_bound_by`.
    fn names_bound_by(&mut self, scope: Node<'t>) -> &HashSet<String> {
        let scope_key = key(scope);
        if !self.bound.contains_key(&scope_key) {
            let strict = self.is_strict(scope);
            let mut names = Vec::new();
            declared_names(scope, strict, self.source, &mut names);
            self.bound.insert(scope_key, names.into_iter().collect());
        }
        &self.bound[&scope_key]
    }

    fn is_scope(node: Node<'_>) -> bool {
        kind_in(node, &FUNCTIONS)
            || kind_in(node, &ISOLATED_VAR_SCOPES)
            || kind_in(node, &OTHER_SCOPES)
    }

    /// `binding_scope`: the nearest scope binding the name, the module
    /// included; None when nothing binds it.
    fn binding_scope(&mut self, identifier: Node<'t>) -> Option<Node<'t>> {
        let name = self.text(identifier);
        let root = self.root;
        let mut scope = identifier.parent();
        while let Some(here) = scope.filter(|here| here.id() != root.id()) {
            if Self::is_scope(here) && self.names_bound_by(here).contains(&name) {
                return Some(here);
            }
            scope = here.parent();
        }
        if self.top_names.is_none() {
            let mut names = Vec::new();
            module_names(root, self.source, &mut names);
            self.top_names = Some(names.into_iter().collect());
        }
        self.top_names
            .as_ref()
            .is_some_and(|names| names.contains(&name))
            .then_some(root)
    }

    /// `declarations_in`.
    fn declarations_in(&mut self, scope: Node<'t>, name: &str) -> usize {
        let scope_key = key(scope);
        if !self.declared.contains_key(&scope_key) {
            let mut counts = HashMap::new();
            for bound in self.declared_in(scope) {
                *counts.entry(bound).or_insert(0) += 1;
            }
            self.declared.insert(scope_key, counts);
        }
        self.declared[&scope_key].get(name).copied().unwrap_or(0)
    }

    /// Every declaration `scope` holds, by the name it binds.
    fn declared_in(&mut self, scope: Node<'t>) -> Vec<String> {
        let strict = self.is_strict(scope);
        let mut names = Vec::new();
        if scope.id() == self.root.id() {
            module_names(scope, self.source, &mut names);
        } else if kind_in(scope, &FUNCTIONS) {
            function_scope_names(scope, strict, self.source, &mut names);
        } else if kind_in(scope, &ISOLATED_VAR_SCOPES) {
            declared_names(scope, strict, self.source, &mut names);
        } else {
            declared_names(scope, strict, self.source, &mut names);
            if let Some(owner) = scope.parent().filter(|owner| {
                (kind_in(*owner, &FUNCTIONS) || kind_in(*owner, &ISOLATED_VAR_SCOPES))
                    && owner
                        .child_by_field_name(sx::FIELD_BODY)
                        .is_some_and(|body| body.id() == scope.id())
            }) {
                if kind_in(owner, &FUNCTIONS) {
                    function_scope_names(owner, strict, self.source, &mut names);
                } else {
                    declared_names(owner, strict, self.source, &mut names);
                }
            }
        }
        names
    }

    /// `_reassigned`: each binding something writes after its declaration.
    fn reassigned(&mut self) -> &HashSet<Binding> {
        if self.reassigned.is_none() {
            let root = self.root;
            let strict = self.is_strict(root);
            let mut found = HashSet::new();
            for node in subtree(root) {
                if strict && kind_in(node, &HOISTED) {
                    continue;
                }
                for (target, module_level) in reassignment_targets(node, root) {
                    let name = self.text(target);
                    if name.is_empty() {
                        continue;
                    }
                    let scope = if module_level {
                        None
                    } else {
                        self.binding_scope(target)
                    };
                    found.insert((name, key(scope.unwrap_or(root))));
                }
            }
            self.reassigned = Some(found);
        }
        self.reassigned.get_or_insert_with(HashSet::new)
    }

    /// `_is_settled`: one declaration binds the name in `scope` and nothing
    /// writes it.
    fn is_settled(&mut self, identifier: Node<'t>, scope: Node<'t>) -> bool {
        let name = self.text(identifier);
        !name.is_empty()
            && !self.reassigned().contains(&(name.clone(), key(scope)))
            && self.declarations_in(scope, &name) == 1
    }

    /// `_settled_value`.
    fn settled_value(&mut self, identifier: Node<'t>, scope: Node<'t>) -> Option<Node<'t>> {
        if !self.is_settled(identifier, scope) {
            return None;
        }
        let (name, source) = (self.text(identifier), self.source);
        let value = self
            .const_values
            .entry(key(scope))
            .or_insert_with(|| sole_const_values(scope, source))
            .get(&name)
            .copied()
            .flatten();
        cast_free(value)
    }

    /// `_bindings`.
    fn bindings(&mut self, builtin: Builtin) -> &(HashSet<Binding>, HashSet<Binding>) {
        if !self.builtins.contains_key(&builtin) {
            let (exports, modules) = builtin_locals(self.root, builtin, self.source);
            let found = (self.keyed(&exports), self.keyed(&modules));
            self.builtins.insert(builtin, found);
        }
        &self.builtins[&builtin]
    }

    fn keyed(&mut self, locals: &[Node<'t>]) -> HashSet<Binding> {
        let mut found = HashSet::new();
        for local in locals {
            let name = self.text(*local);
            if name.is_empty() {
                continue;
            }
            if let Some(scope) = self.binding_scope(*local) {
                found.insert((name, key(scope)));
            }
        }
        found
    }

    // ------------------------------------------------------ the loader

    /// `_loader_base`.
    fn loader(&mut self, node: Option<Node<'t>>, hops: usize) -> Option<String> {
        let node = cast_free(node).filter(|_| hops <= HOPS)?;
        if node.kind() != sx::CALL_EXPRESSION {
            let value = self.through_binding(node)?;
            return self.loader(value, hops + 1);
        }
        if !self.is_export(
            node.child_by_field_name(sx::FIELD_FUNCTION),
            0,
            CREATE_REQUIRE,
        ) {
            return None;
        }
        let first = call_arguments(node).into_iter().next()?;
        self.file_base(Some(first), 0)
    }

    /// The settled value of the binding `node` names, for `_through_binding`:
    /// None when it is no identifier or nothing binds it; Some(None) when
    /// the binding has no settled value.
    fn through_binding(&mut self, node: Node<'t>) -> Option<Option<Node<'t>>> {
        if node.kind() != sx::IDENTIFIER {
            return None;
        }
        let scope = self.binding_scope(node)?;
        Some(self.settled_value(node, scope))
    }

    /// `_file_base`.
    fn file_base(&mut self, node: Option<Node<'t>>, hops: usize) -> Option<String> {
        let node = cast_free(node).filter(|_| hops <= HOPS)?;
        if let Some(own) = self.own_location_base(node) {
            return Some(own.to_owned());
        }
        match node.kind() {
            sx::NEW_EXPRESSION => self.url_base(node, hops),
            sx::CALL_EXPRESSION => self.converted_base(node, hops),
            _ => {
                let value = self.through_binding(node)?;
                self.file_base(value, hops + 1)
            }
        }
    }

    /// `_own_location_base`.
    fn own_location_base(&mut self, node: Node<'t>) -> Option<&'static str> {
        if self.is_import_meta(node, &META_FILE) || self.is_global(Some(node), FILENAME) {
            return Some(CURRENT);
        }
        if self.is_import_meta(node, &META_DIRECTORY) || self.is_global(Some(node), DIRNAME) {
            return Some(PARENT);
        }
        None
    }

    /// `_url_base`.
    fn url_base(&mut self, url: Node<'t>, hops: usize) -> Option<String> {
        let constructor = cast_free(url.child_by_field_name(sx::FIELD_CONSTRUCTOR));
        if !self.is_global(constructor, URL) {
            return None;
        }
        let arguments = call_arguments(url);
        if arguments.len() == 1 {
            return self
                .is_module_url(Some(arguments[0]), hops)
                .then(|| CURRENT.to_owned());
        }
        if arguments.is_empty() || !self.is_module_url(Some(arguments[1]), hops) {
            return None;
        }
        let path = self.settled_string(Some(arguments[0]), hops);
        relative_url_directory(path)
    }

    /// `_converted_base`.
    fn converted_base(&mut self, call: Node<'t>, hops: usize) -> Option<String> {
        let callee = call.child_by_field_name(sx::FIELD_FUNCTION);
        let first = call_arguments(call).into_iter().next()?;
        let converted = CONVERTERS
            .iter()
            .any(|converter| self.is_export(callee, 0, *converter));
        if !converted {
            return None;
        }
        self.file_base(Some(first), hops + 1)
    }

    /// `_is_module_url`.
    fn is_module_url(&mut self, node: Option<Node<'t>>, hops: usize) -> bool {
        let Some(node) = cast_free(node).filter(|_| hops <= HOPS) else {
            return false;
        };
        if self.is_import_meta(node, &META_URL) {
            return true;
        }
        if node.kind() != sx::IDENTIFIER {
            return false;
        }
        let Some(scope) = self.binding_scope(node) else {
            return false;
        };
        let value = self.settled_value(node, scope);
        self.is_module_url(value, hops + 1)
    }

    /// `_settled_string`.
    fn settled_string(&mut self, node: Option<Node<'t>>, hops: usize) -> Option<String> {
        let node = cast_free(node).filter(|_| hops <= HOPS)?;
        if node.kind() == sx::STRING {
            return plain_string(node, self.source);
        }
        let value = self.through_binding(node)?;
        self.settled_string(value, hops + 1)
    }

    /// `_is_global`: `name` itself, which nothing in the module binds or
    /// overwrites.
    fn is_global(&mut self, node: Option<Node<'t>>, name: &str) -> bool {
        let Some(node) = node.filter(|node| node.kind() == sx::IDENTIFIER) else {
            return false;
        };
        if self.text(node) != name || self.binding_scope(node).is_some() {
            return false;
        }
        let root = key(self.root);
        !self.reassigned().contains(&(name.to_owned(), root))
    }

    /// `_is_import_meta`.
    fn is_import_meta(&self, node: Node<'t>, properties: &[&str]) -> bool {
        if node.kind() != sx::MEMBER_EXPRESSION {
            return false;
        }
        let meta = cast_free(node.child_by_field_name(sx::FIELD_OBJECT));
        let is_meta = meta.is_some_and(|meta| {
            meta.kind() == sx::META_PROPERTY
                && meta
                    .child(0)
                    .is_some_and(|first| first.kind() == sx::IMPORT)
        });
        is_meta
            && node
                .child_by_field_name(sx::FIELD_PROPERTY)
                .is_some_and(|property| properties.contains(&self.text(property).as_str()))
    }

    /// `_is_export`: `builtin`'s export, imported, destructured or read off
    /// its module, or a settled alias of either.
    fn is_export(&mut self, node: Option<Node<'t>>, hops: usize, builtin: Builtin) -> bool {
        let Some(node) = cast_free(node).filter(|_| hops <= HOPS) else {
            return false;
        };
        if node.kind() == sx::MEMBER_EXPRESSION {
            let named = node
                .child_by_field_name(sx::FIELD_PROPERTY)
                .is_some_and(|property| self.text(property) == builtin.export);
            return named
                && self.is_builtin(
                    node.child_by_field_name(sx::FIELD_OBJECT),
                    hops + 1,
                    builtin,
                );
        }
        match self.resolves(node, true, builtin) {
            Resolved::Yes => true,
            Resolved::No => false,
            Resolved::Through(value) => self.is_export(value, hops + 1, builtin),
        }
    }

    /// `_is_builtin`: the built-in module itself.
    fn is_builtin(&mut self, node: Option<Node<'t>>, hops: usize, builtin: Builtin) -> bool {
        let Some(node) = cast_free(node).filter(|_| hops <= HOPS) else {
            return false;
        };
        if loads_builtin(Some(node), &builtin.specifiers, self.source) {
            return true;
        }
        match self.resolves(node, false, builtin) {
            Resolved::Yes => true,
            Resolved::No => false,
            Resolved::Through(value) => self.is_builtin(value, hops + 1, builtin),
        }
    }

    /// `_resolves`: an identifier whose binding is one of the imported
    /// ones, or else the settled value to follow.
    fn resolves(&mut self, node: Node<'t>, exports: bool, builtin: Builtin) -> Resolved<'t> {
        if node.kind() != sx::IDENTIFIER {
            return Resolved::No;
        }
        let Some(scope) = self.binding_scope(node) else {
            return Resolved::No;
        };
        if !self.is_settled(node, scope) {
            return Resolved::No;
        }
        let binding = (self.text(node), key(scope));
        let (export_bindings, module_bindings) = self.bindings(builtin);
        let imported = if exports {
            export_bindings
        } else {
            module_bindings
        };
        if imported.contains(&binding) {
            return Resolved::Yes;
        }
        Resolved::Through(self.settled_value(node, scope))
    }
}

/// What `_resolves` makes of an identifier.
enum Resolved<'t> {
    Yes,
    No,
    Through(Option<Node<'t>>),
}

/// `_reassignment_targets`: the identifiers `node` writes after their
/// declaration, each with whether it rebinds the module's own name.
fn reassignment_targets<'t>(node: Node<'t>, root: Node<'t>) -> Vec<(Node<'t>, bool)> {
    let written = if kind_in(node, &ASSIGNMENTS) {
        node.child_by_field_name(sx::FIELD_LEFT)
    } else if node.kind() == sx::UPDATE_EXPRESSION {
        node.child_by_field_name(sx::FIELD_ARGUMENT)
    } else if node.kind() == sx::FOR_IN_STATEMENT
        && node.child_by_field_name(sx::FIELD_KIND).is_none()
    {
        node.child_by_field_name(sx::FIELD_LEFT)
    } else if rebinds_module_name(node, root) {
        let rebound: Vec<Option<Node<'t>>> = if node.kind() == sx::VARIABLE_DECLARATION {
            named_children(node)
                .into_iter()
                .filter(|declarator| declarator.kind() == sx::VARIABLE_DECLARATOR)
                .map(|declarator| declarator.child_by_field_name(sx::FIELD_NAME))
                .collect()
        } else {
            vec![node.child_by_field_name(sx::FIELD_NAME)]
        };
        return rebound
            .into_iter()
            .flat_map(pattern_identifiers)
            .map(|target| (target, true))
            .collect();
    } else {
        return Vec::new();
    };
    let Some(target) = cast_free(written) else {
        return Vec::new();
    };
    let targets = if target.kind() == sx::IDENTIFIER {
        vec![target]
    } else if kind_in(target, &PATTERNS) {
        pattern_identifiers(Some(target))
    } else {
        Vec::new()
    };
    targets.into_iter().map(|target| (target, false)).collect()
}

/// `_rebinds_module_name`: a `var` or function declared in a module-level
/// block.
fn rebinds_module_name(node: Node<'_>, root: Node<'_>) -> bool {
    let declares = matches!(
        node.kind(),
        sx::VARIABLE_DECLARATION | sx::FUNCTION_DECLARATION | sx::GENERATOR_FUNCTION_DECLARATION
    );
    if !declares || node.parent().is_some_and(|parent| parent.id() == root.id()) {
        return false;
    }
    let mut current = node.parent();
    while let Some(here) = current {
        if kind_in(here, &VAR_SCOPE_BOUNDARIES) {
            return false;
        }
        current = here.parent();
    }
    true
}

/// `_sole_const_value` of every name `scope` declares: the value the one
/// declarator binding the name gives it when that is a `const`, and None
/// for a name more than one declarator binds.
fn sole_const_values<'t>(scope: Node<'t>, source: &[u8]) -> HashMap<String, Option<Node<'t>>> {
    let mut values = HashMap::new();
    for declarator in scope_declarations(scope)
        .into_iter()
        .flat_map(named_children)
        .filter(|declarator| declarator.kind() == sx::VARIABLE_DECLARATOR)
    {
        let Some(target) = declarator
            .child_by_field_name(sx::FIELD_NAME)
            .filter(|target| target.kind() == sx::IDENTIFIER)
        else {
            continue;
        };
        values
            .entry(text(target, source))
            .and_modify(|value| *value = None)
            .or_insert_with(|| const_value(declarator));
    }
    values
}

/// The value a declarator gives its name when it is a `const`.
fn const_value(declarator: Node<'_>) -> Option<Node<'_>> {
    let constant = declarator.parent().is_some_and(|declaration| {
        declaration.kind() == sx::LEXICAL_DECLARATION
            && declaration
                .child_by_field_name(sx::FIELD_KIND)
                .is_some_and(|kind| kind.kind() == sx::CONST)
    });
    constant
        .then(|| declarator.child_by_field_name(sx::FIELD_VALUE))
        .flatten()
}

/// `_scope_declarations`.
fn scope_declarations(scope: Node<'_>) -> Vec<Node<'_>> {
    if kind_in(scope, &FUNCTIONS) {
        let Some(body) = scope
            .child_by_field_name(sx::FIELD_BODY)
            .filter(|body| body.kind() == sx::STATEMENT_BLOCK)
        else {
            return Vec::new();
        };
        let statements = named_children(body);
        let mut found: Vec<Node<'_>> = statements
            .iter()
            .copied()
            .filter(|statement| kind_in(*statement, &DECLARATIONS))
            .collect();
        let mut pending: std::collections::VecDeque<Node<'_>> = statements
            .into_iter()
            .filter(|statement| statement.kind() != sx::VARIABLE_DECLARATION)
            .collect();
        while let Some(node) = pending.pop_front() {
            if node.kind() == sx::VARIABLE_DECLARATION {
                found.push(node);
            } else if !kind_in(node, &FUNCTIONS) {
                pending.extend(named_children(node));
            }
        }
        return found;
    }
    if scope.kind() == sx::FOR_STATEMENT {
        return scope
            .child_by_field_name(sx::FIELD_INITIALIZER)
            .filter(|initializer| kind_in(*initializer, &DECLARATIONS))
            .into_iter()
            .collect();
    }
    let statements = if kind_in(scope, &BLOCKS) {
        block_statements(scope)
    } else {
        named_children(scope)
    };
    statements
        .into_iter()
        .map(|statement| {
            if statement.kind() == sx::EXPORT_STATEMENT {
                statement
                    .child_by_field_name(sx::FIELD_DECLARATION)
                    .unwrap_or(statement)
            } else {
                statement
            }
        })
        .filter(|statement| kind_in(*statement, &DECLARATIONS))
        .collect()
}

/// `_builtin_locals`: the locals the module binds `builtin`'s export to,
/// and the ones it binds the built-in module itself to.
fn builtin_locals<'t>(
    root: Node<'t>,
    builtin: Builtin,
    source: &[u8],
) -> (Vec<Node<'t>>, Vec<Node<'t>>) {
    let mut exports = Vec::new();
    let mut modules = Vec::new();
    for node in subtree(root) {
        if node.kind() == sx::IMPORT_STATEMENT
            && string_content(node.child_by_field_name(sx::FIELD_SOURCE), source)
                .is_some_and(|specifier| builtin.specifiers.contains(&specifier.as_str()))
        {
            for part in subtree(node) {
                if part.kind() == sx::IMPORT_SPECIFIER {
                    exports.extend(export_specifier(part, builtin.export, source));
                } else if let Some(local) = import_local(part) {
                    modules.push(local);
                }
            }
        } else if node.kind() == sx::VARIABLE_DECLARATOR
            && loads_builtin(
                node.child_by_field_name(sx::FIELD_VALUE),
                &builtin.specifiers,
                source,
            )
        {
            if let Some(pattern) = node
                .child_by_field_name(sx::FIELD_NAME)
                .filter(|pattern| pattern.kind() == sx::OBJECT_PATTERN)
            {
                exports.extend(destructured(pattern, builtin.export, source));
            }
        }
    }
    (exports, modules)
}

/// `_export_specifier`.
fn export_specifier<'t>(specifier: Node<'t>, export: &str, source: &[u8]) -> Option<Node<'t>> {
    let name = specifier.child_by_field_name(sx::FIELD_NAME);
    let local = specifier.child_by_field_name(sx::FIELD_ALIAS).or(name);
    let spelled = name.and_then(|name| {
        if name.kind() == sx::STRING {
            string_content(Some(name), source)
        } else {
            Some(text(name, source))
        }
    });
    (spelled.as_deref() == Some(export))
        .then_some(local)
        .flatten()
        .filter(|local| local.kind() == sx::IDENTIFIER)
}

/// `_destructured`.
fn destructured<'t>(pattern: Node<'t>, key_name: &str, source: &[u8]) -> Vec<Node<'t>> {
    let mut found = Vec::new();
    for part in named_children(pattern) {
        if part.kind() == sx::SHORTHAND_PROPERTY_IDENTIFIER_PATTERN {
            if text(part, source) == key_name {
                found.push(part);
            }
        } else if part.kind() == sx::PAIR_PATTERN {
            let property = part
                .child_by_field_name(sx::FIELD_KEY)
                .and_then(|key_node| {
                    if key_node.kind() == sx::PROPERTY_IDENTIFIER {
                        Some(text(key_node, source))
                    } else {
                        string_content(Some(key_node), source)
                    }
                });
            if let Some(value) = part
                .child_by_field_name(sx::FIELD_VALUE)
                .filter(|value| value.kind() == sx::IDENTIFIER)
            {
                if property.as_deref() == Some(key_name) {
                    found.push(value);
                }
            }
        }
    }
    found
}

/// `_loads_builtin`: `require("node:module")` or `[await] import("module")`.
fn loads_builtin(value: Option<Node<'_>>, specifiers: &[&str], source: &[u8]) -> bool {
    let mut value = cast_free(value);
    if let Some(awaited) = value.filter(|value| value.kind() == sx::AWAIT_EXPRESSION) {
        value = cast_free(awaited.named_child(0));
    }
    let Some(call) = value.filter(|value| value.kind() == sx::CALL_EXPRESSION) else {
        return false;
    };
    let loader = call
        .child_by_field_name(sx::FIELD_FUNCTION)
        .is_some_and(|callee| {
            &source[callee.byte_range()] == REQUIRE.as_bytes() || callee.kind() == sx::IMPORT
        });
    loader
        && call_arguments(call).first().is_some_and(|first| {
            string_content(Some(*first), source)
                .is_some_and(|specifier| specifiers.contains(&specifier.as_str()))
        })
}

/// `_plain_string`: a string literal with no escape.
fn plain_string(node: Node<'_>, source: &[u8]) -> Option<String> {
    let parts = named_children(node);
    match parts.as_slice() {
        [] => Some(String::new()),
        [fragment] if fragment.kind() == sx::STRING_FRAGMENT => Some(text(*fragment, source)),
        _ => None,
    }
}
