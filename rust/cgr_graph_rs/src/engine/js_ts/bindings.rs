//! Lexical scope resolution and member-write indexing for JS/TS object literal
//! bindings (`LocalBindings.member_written` and `_Module` in
//! `codebase_rag/parsers/js_ts/commonjs_exports.py`).

use std::collections::{HashMap, HashSet};

use tree_sitter::Node;

use super::extract::kind_in;
use super::syntax as sx;
use crate::engine::go::extract::{named_children, text};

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
const WRAPPERS: [&str; 4] = [
    sx::AS_EXPRESSION,
    sx::SATISFIES_EXPRESSION,
    sx::NON_NULL_EXPRESSION,
    sx::PARENTHESIZED_EXPRESSION,
];
const CAST_WRAPPERS: [&str; 5] = [
    sx::AS_EXPRESSION,
    sx::SATISFIES_EXPRESSION,
    sx::NON_NULL_EXPRESSION,
    sx::PARENTHESIZED_EXPRESSION,
    sx::TYPE_ASSERTION,
];
const USE_STRICT: &[u8] = b"use strict";

type Key = (usize, usize, u16);
type Binding = (String, Key);

fn key(node: Node<'_>) -> Key {
    (node.start_byte(), node.end_byte(), node.kind_id())
}

fn subtree(root: Node<'_>) -> Vec<Node<'_>> {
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

fn unwrapped(mut node: Option<Node<'_>>) -> Option<Node<'_>> {
    while let Some(here) = node.filter(|n| kind_in(*n, &WRAPPERS)) {
        let Some(child) = here.named_child(0) else {
            break;
        };
        node = Some(child);
    }
    node
}

fn cast_free(node: Option<Node<'_>>) -> Option<Node<'_>> {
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

fn outermost<'t>(mut node: Node<'t>) -> (Node<'t>, Option<Node<'t>>) {
    let mut parent = node.parent();
    while let Some(here) = parent.filter(|p| kind_in(*p, &WRAPPERS)) {
        node = here;
        parent = here.parent();
    }
    (node, parent)
}

fn string_content(node: Option<Node<'_>>, source: &[u8]) -> Option<String> {
    let node = node.filter(|node| node.kind() == sx::STRING)?;
    named_children(node)
        .into_iter()
        .find(|child| child.kind() == sx::STRING_FRAGMENT)
        .map(|fragment| text(fragment, source))
}

fn property_key(key: Option<Node<'_>>, source: &[u8]) -> Option<String> {
    let key = key?;
    if key.kind() == sx::PROPERTY_IDENTIFIER {
        return Some(text(key, source));
    }
    string_content(Some(key), source)
}

fn pattern_identifiers(pattern: Option<Node<'_>>) -> Vec<Node<'_>> {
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

fn declarator_names(declaration: Node<'_>, source: &[u8], out: &mut Vec<String>) {
    for declarator in named_children(declaration) {
        if declarator.kind() == sx::VARIABLE_DECLARATOR {
            pattern_names(declarator.child_by_field_name(sx::FIELD_NAME), source, out);
        }
    }
}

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

fn declares_var(lp: Node<'_>) -> bool {
    lp.child_by_field_name(sx::FIELD_KIND)
        .is_some_and(|kind| kind.kind() == sx::VAR)
}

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

fn declared_names(scope: Node<'_>, strict: bool, source: &[u8], out: &mut Vec<String>) {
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

fn import_local(part: Node<'_>) -> Option<Node<'_>> {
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

fn is_written(node: Node<'_>) -> bool {
    let (mut child, mut parent) = outermost(node);
    while let Some(here) = parent.filter(|p| kind_in(*p, &PATTERNS)) {
        let non_target = (matches!(
            here.kind(),
            sx::ASSIGNMENT_PATTERN | sx::OBJECT_ASSIGNMENT_PATTERN
        ) && here
            .child_by_field_name(sx::FIELD_LEFT)
            .is_none_or(|left| left.id() != child.id()))
            || (here.kind() == sx::PAIR_PATTERN
                && here
                    .child_by_field_name(sx::FIELD_VALUE)
                    .is_none_or(|val| val.id() != child.id()));
        if non_target {
            return false;
        }
        child = here;
        parent = here.parent();
    }
    let Some(parent) = parent else {
        return false;
    };
    if kind_in(parent, &ASSIGNMENTS) || parent.kind() == sx::FOR_IN_STATEMENT {
        return parent
            .child_by_field_name(sx::FIELD_LEFT)
            .is_some_and(|left| left.id() == child.id());
    }
    if parent.kind() == sx::UPDATE_EXPRESSION {
        return true;
    }
    if parent.kind() == sx::UNARY_EXPRESSION {
        return parent
            .child_by_field_name(sx::FIELD_OPERATOR)
            .is_some_and(|op| op.kind() == "delete");
    }
    false
}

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

/// Scope and member-write index for one module's object literal bindings.
pub struct MemberWrites<'t> {
    root: Node<'t>,
    module_strict: Option<bool>,
    bound: HashMap<Key, HashSet<String>>,
    top_names: Option<HashSet<String>>,
    reassigned: Option<HashSet<Binding>>,
    member_writes: Option<HashMap<Binding, HashSet<Option<String>>>>,
}

impl<'t> MemberWrites<'t> {
    pub fn new(root: Node<'t>) -> Self {
        Self {
            root,
            module_strict: None,
            bound: HashMap::new(),
            top_names: None,
            reassigned: None,
            member_writes: None,
        }
    }

    pub fn member_written(
        &mut self,
        identifier: Node<'t>,
        member_key: Option<&str>,
        mutable: bool,
        source: &[u8],
    ) -> bool {
        let name = text(identifier, source);
        if name.is_empty() {
            return false;
        }
        let Some(scope) = self.binding_scope(identifier, source) else {
            return true;
        };
        let binding = (name, key(scope));
        if mutable && self.reassigned(source).contains(&binding) {
            return true;
        }
        if self.member_writes.is_none() {
            self.member_writes = Some(self.index_member_writes(source));
        }
        self.member_writes
            .as_ref()
            .and_then(|writes| writes.get(&binding))
            .is_some_and(|keys| {
                keys.contains(&None) || keys.contains(&member_key.map(str::to_owned))
            })
    }

    fn is_strict(&mut self, scope: Node<'t>, source: &[u8]) -> bool {
        let root = self.root;
        let module_strict = match self.module_strict {
            Some(strict) => strict,
            None => {
                let es = named_children(root).iter().any(|child| {
                    child.kind() == sx::IMPORT_STATEMENT || child.kind() == sx::EXPORT_STATEMENT
                });
                let strict = es || has_use_strict(Some(root), source);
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
                    && has_use_strict(here.child_by_field_name(sx::FIELD_BODY), source))
            {
                return true;
            }
            node = here.parent();
        }
        false
    }

    fn names_bound_by(&mut self, scope: Node<'t>, source: &[u8]) -> &HashSet<String> {
        let scope_key = key(scope);
        if !self.bound.contains_key(&scope_key) {
            let strict = self.is_strict(scope, source);
            let mut names = Vec::new();
            declared_names(scope, strict, source, &mut names);
            self.bound.insert(scope_key, names.into_iter().collect());
        }
        &self.bound[&scope_key]
    }

    /// `is_js_binding_shadowed_at`: whether a parameter or a local or block
    /// binding below the module holds the name at the byte.
    pub fn is_shadowed_at(&mut self, at: usize, name: &str, source: &[u8]) -> bool {
        let root = self.root;
        let mut scope = root.descendant_for_byte_range(at, at);
        while let Some(here) = scope.filter(|here| here.id() != root.id()) {
            if Self::is_scope(here) && self.names_bound_by(here, source).contains(name) {
                return true;
            }
            scope = here.parent();
        }
        false
    }

    fn is_scope(node: Node<'_>) -> bool {
        kind_in(node, &FUNCTIONS)
            || kind_in(node, &ISOLATED_VAR_SCOPES)
            || kind_in(node, &OTHER_SCOPES)
    }

    fn binding_scope(&mut self, identifier: Node<'t>, source: &[u8]) -> Option<Node<'t>> {
        let name = text(identifier, source);
        let root = self.root;
        let mut scope = identifier.parent();
        while let Some(here) = scope.filter(|here| here.id() != root.id()) {
            if Self::is_scope(here) && self.names_bound_by(here, source).contains(&name) {
                return Some(here);
            }
            scope = here.parent();
        }
        if self.top_names.is_none() {
            let mut names = Vec::new();
            module_names(root, source, &mut names);
            self.top_names = Some(names.into_iter().collect());
        }
        self.top_names
            .as_ref()
            .is_some_and(|names| names.contains(&name))
            .then_some(root)
    }

    fn record_reassignment(
        &mut self,
        target: Node<'t>,
        module_level: bool,
        source: &[u8],
        found: &mut HashSet<Binding>,
    ) {
        let name = text(target, source);
        if name.is_empty() {
            return;
        }
        let scope = if module_level {
            None
        } else {
            self.binding_scope(target, source)
        };
        found.insert((name, key(scope.unwrap_or(self.root))));
    }

    fn reassigned(&mut self, source: &[u8]) -> &HashSet<Binding> {
        if self.reassigned.is_none() {
            let root = self.root;
            let strict = self.is_strict(root, source);
            let mut found = HashSet::new();
            for node in subtree(root) {
                if strict && kind_in(node, &HOISTED) {
                    continue;
                }
                for (target, module_level) in reassignment_targets(node, root) {
                    self.record_reassignment(target, module_level, source, &mut found);
                }
            }
            self.reassigned = Some(found);
        }
        self.reassigned.get_or_insert_with(HashSet::new)
    }

    fn member_write_entry(
        &mut self,
        node: Node<'t>,
        source: &[u8],
    ) -> Option<(Binding, Option<String>)> {
        if (node.kind() != sx::MEMBER_EXPRESSION && node.kind() != sx::SUBSCRIPT_EXPRESSION)
            || !is_written(node)
        {
            return None;
        }
        let receiver = cast_free(node.child_by_field_name(sx::FIELD_OBJECT))
            .filter(|receiver| receiver.kind() == sx::IDENTIFIER)?;
        let name = text(receiver, source);
        if name.is_empty() {
            return None;
        }
        let scope = self.binding_scope(receiver, source)?;
        let prop_key = if node.kind() == sx::MEMBER_EXPRESSION {
            node.child_by_field_name(sx::FIELD_PROPERTY)
                .map(|property| text(property, source))
        } else {
            property_key(unwrapped(node.child_by_field_name(sx::FIELD_INDEX)), source)
        };
        Some(((name, key(scope)), prop_key))
    }

    fn index_member_writes(&mut self, source: &[u8]) -> HashMap<Binding, HashSet<Option<String>>> {
        let mut writes: HashMap<Binding, HashSet<Option<String>>> = HashMap::new();
        for node in subtree(self.root) {
            if let Some((binding, prop_key)) = self.member_write_entry(node, source) {
                writes.entry(binding).or_default().insert(prop_key);
            }
        }
        writes
    }
}
