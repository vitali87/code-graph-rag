//! What a CommonJS module publishes (`commonjs_export_bindings` and
//! `is_commonjs_module` in `codebase_rag/parsers/js_ts/commonjs_exports.py`),
//! read as conservatively as Python reads it: the module's export table
//! when `module.exports` is its whole API.
//!
//! A module is CommonJS when it has no value `export` statement and a
//! publication runs while it loads. Its publications are read from a small
//! subset: statements at its top level, or at the top level of a synchronous
//! function called on the spot, each an assignment chain to `module.exports`,
//! `exports` or a property of them, `Object.assign` onto them,
//! `Object.freeze` of such a chain, `Object.defineProperty` of a name, or
//! TypeScript's `export =`, possibly joined by commas. Any other reference
//! to the exports must read them; a write elsewhere, `eval`, `with`, an
//! early `return` or the load-time `this` or `arguments` leaves the exports
//! unknowable, and nothing is published. A published value names a binding
//! only when it is a bare name declared once at the top level, reassigned
//! nowhere and declared as nothing that rivals it.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};

use tree_sitter::Node;

use super::extract::kind_in;
use super::loader::{
    cast_free, declarator_names, declared_names, import_local, key, pattern_names, string_content,
    subtree, Key,
};
use super::syntax as sx;
use super::tables::{Published, ASSIGNED};
use crate::engine::go::extract::{children, named_children, text};

const EXPORTS: &[u8] = b"exports";
const MODULE: &[u8] = b"module";
const REQUIRE: &[u8] = b"require";
const ARGUMENTS: &[u8] = b"arguments";
const EVAL: &[u8] = b"eval";
const OBJECT_ASSIGN: &[u8] = b"Object.assign";
const OBJECT_FREEZE: &[u8] = b"Object.freeze";
const OBJECT_DEFINE_PROPERTY: &[u8] = b"Object.defineProperty";
/// The methods that call a function on the spot (`cs.JS_METHOD_CALL`,
/// `cs.JS_METHOD_APPLY`).
pub const INVOKE_METHODS: [&str; 2] = ["call", "apply"];
/// Wrappers that pass their operand's value through unchanged.
const WRAPPERS: [&str; 4] = [
    sx::AS_EXPRESSION,
    sx::SATISFIES_EXPRESSION,
    sx::NON_NULL_EXPRESSION,
    sx::PARENTHESIZED_EXPRESSION,
];
const FUNCTIONS: [&str; 6] = [
    sx::FUNCTION_DECLARATION,
    sx::GENERATOR_FUNCTION_DECLARATION,
    sx::FUNCTION_EXPRESSION,
    sx::GENERATOR_FUNCTION,
    sx::ARROW_FUNCTION,
    sx::METHOD_DEFINITION,
];
const INVOKABLE: [&str; 2] = [sx::FUNCTION_EXPRESSION, sx::ARROW_FUNCTION];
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
const SCOPES: [&str; 14] = [
    sx::FUNCTION_DECLARATION,
    sx::GENERATOR_FUNCTION_DECLARATION,
    sx::FUNCTION_EXPRESSION,
    sx::GENERATOR_FUNCTION,
    sx::ARROW_FUNCTION,
    sx::METHOD_DEFINITION,
    sx::CLASS_STATIC_BLOCK,
    sx::INTERNAL_MODULE,
    sx::MODULE,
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
const NAMED_DECLARATIONS: [&str; 3] = [
    sx::FUNCTION_DECLARATION,
    sx::GENERATOR_FUNCTION_DECLARATION,
    sx::CLASS_DECLARATION,
];
/// A value the registry may register under the name it is declared as.
const CALLABLE_VALUES: [&str; 4] = [
    sx::CLASS,
    sx::FUNCTION_EXPRESSION,
    sx::GENERATOR_FUNCTION,
    sx::ARROW_FUNCTION,
];
const NAME_TYPES: [&str; 2] = [sx::IDENTIFIER, sx::SHORTHAND_PROPERTY_IDENTIFIER];
const TYPE_ONLY_DECLARATIONS: [&str; 2] = [sx::INTERFACE_DECLARATION, sx::TYPE_ALIAS_DECLARATION];
const EQUALITY: [&str; 4] = [
    sx::STRICT_EQUAL,
    sx::STRICT_NOT_EQUAL,
    sx::EQUAL,
    sx::NOT_EQUAL,
];

/// The kinds of declaration that decide whether a published name is
/// certain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Import,
    Callable,
    Value,
}

#[derive(Debug, Clone, Copy)]
struct Declaration {
    top: bool,
    kind: Kind,
}

fn bytes<'s>(node: Node<'_>, source: &'s [u8]) -> &'s [u8] {
    &source[node.byte_range()]
}

fn same(a: Option<Node<'_>>, b: Node<'_>) -> bool {
    a.is_some_and(|a| a.id() == b.id())
}

/// `_unwrapped`: the value under parentheses and casts.
fn unwrapped(node: Option<Node<'_>>) -> Option<Node<'_>> {
    let mut node = node?;
    while kind_in(node, &WRAPPERS) {
        match node.named_child(0) {
            Some(inner) => node = inner,
            None => break,
        }
    }
    Some(node)
}

/// `_outermost`: the node with its wrappers, and what holds them.
fn outermost(node: Node<'_>) -> (Node<'_>, Option<Node<'_>>) {
    let mut node = node;
    let mut parent = node.parent();
    while let Some(holder) = parent.filter(|holder| kind_in(*holder, &WRAPPERS)) {
        node = holder;
        parent = holder.parent();
    }
    (node, parent)
}

fn arguments(call: Node<'_>) -> Vec<Node<'_>> {
    call.child_by_field_name(sx::FIELD_ARGUMENTS)
        .map(named_children)
        .unwrap_or_default()
}

fn is_bare_exports(node: Option<Node<'_>>, source: &[u8]) -> bool {
    node.is_some_and(|node| node.kind() == sx::IDENTIFIER && bytes(node, source) == EXPORTS)
}

fn is_module_exports(node: Option<Node<'_>>, source: &[u8]) -> bool {
    let Some(node) = node.filter(|node| node.kind() == sx::MEMBER_EXPRESSION) else {
        return false;
    };
    let owner = node.child_by_field_name(sx::FIELD_OBJECT);
    let property = node.child_by_field_name(sx::FIELD_PROPERTY);
    match (owner, property) {
        (Some(owner), Some(property)) => {
            owner.kind() == sx::IDENTIFIER
                && bytes(owner, source) == MODULE
                && bytes(property, source) == EXPORTS
        }
        _ => false,
    }
}

fn is_exports_object(node: Option<Node<'_>>, source: &[u8]) -> bool {
    is_bare_exports(node, source) || is_module_exports(node, source)
}

/// `_property_key`.
fn property_key(key: Option<Node<'_>>, source: &[u8]) -> Option<String> {
    match key {
        Some(key) if key.kind() == sx::PROPERTY_IDENTIFIER => Some(text(key, source)),
        _ => string_content(key, source),
    }
}

/// `_export_name`: the X of `exports.X`, `module.exports.X` or
/// `exports['X']`.
fn export_name(target: Option<Node<'_>>, source: &[u8]) -> Option<String> {
    let target = target?;
    if !is_exports_object(
        unwrapped(target.child_by_field_name(sx::FIELD_OBJECT)),
        source,
    ) {
        return None;
    }
    match target.kind() {
        sx::MEMBER_EXPRESSION => target
            .child_by_field_name(sx::FIELD_PROPERTY)
            .map(|property| text(property, source)),
        sx::SUBSCRIPT_EXPRESSION => string_content(
            unwrapped(target.child_by_field_name(sx::FIELD_INDEX)),
            source,
        ),
        _ => None,
    }
}

/// `_exports_base`: the `exports` or `module` an exports target starts
/// from.
fn exports_base<'t>(target: Node<'t>, source: &[u8]) -> Option<Node<'t>> {
    if is_bare_exports(Some(target), source) {
        return Some(target);
    }
    if is_module_exports(Some(target), source) {
        return target.child_by_field_name(sx::FIELD_OBJECT);
    }
    export_name(Some(target), source)?;
    let owner = unwrapped(target.child_by_field_name(sx::FIELD_OBJECT))?;
    exports_base(owner, source)
}

/// `_alias_of`: the exports object a target names or writes a property of.
fn alias_of<'t>(target: Node<'t>, source: &[u8]) -> Node<'t> {
    if is_exports_object(Some(target), source) {
        return target;
    }
    unwrapped(target.child_by_field_name(sx::FIELD_OBJECT)).unwrap_or(target)
}

/// `is_object_export_assignment`: a TypeScript `export = value` whose value
/// is an object literal.
pub fn is_object_export_assignment(statement: Node<'_>) -> bool {
    statement.kind() == sx::EXPORT_STATEMENT
        && is_export_assignment(statement)
        && final_value(statement).is_some_and(|value| value.kind() == sx::OBJECT)
}

/// `_final_value`: the value an `export =` or an assignment chain ends in.
fn final_value(publication: Node<'_>) -> Option<Node<'_>> {
    if publication.kind() == sx::EXPORT_STATEMENT {
        return cast_free(
            named_children(publication)
                .into_iter()
                .find(|child| child.kind() != sx::COMMENT),
        );
    }
    let mut node = Some(publication);
    while let Some(here) = node.filter(|here| here.kind() == sx::ASSIGNMENT_EXPRESSION) {
        node = unwrapped(here.child_by_field_name(sx::FIELD_RIGHT));
    }
    node
}

/// `_named_value`: a value that can name a binding.
fn named_value(value: Option<Node<'_>>) -> Option<Node<'_>> {
    value.filter(|value| kind_in(*value, &NAME_TYPES))
}

/// An exports object's names in the order first set, each with its value,
/// None when it names no binding, a later value replacing an earlier one in
/// place, as Python's dict keeps them. Each name's place is found by the
/// name: a scan of the entries per name costs an object of many names the
/// square of their number.
#[derive(Default)]
struct Names<'t> {
    entries: Vec<(String, Option<Node<'t>>)>,
    places: HashMap<String, usize>,
}

impl<'t> Names<'t> {
    fn set(&mut self, name: String, value: Option<Node<'t>>) {
        match self.places.get(&name) {
            Some(&at) => self.entries[at].1 = value,
            None => {
                self.places.insert(name.clone(), self.entries.len());
                self.entries.push((name, value));
            }
        }
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.places.clear();
    }
}

/// `_object_names`: what an object literal holds; None when a spread or a
/// computed key makes it opaque.
fn object_names<'t>(value: Option<Node<'t>>, source: &[u8]) -> Option<Names<'t>> {
    let value = value.filter(|value| value.kind() == sx::OBJECT)?;
    let mut names = Names::default();
    for child in named_children(value) {
        if child.kind() == sx::COMMENT {
            continue;
        }
        let (name, held) = match child.kind() {
            sx::SHORTHAND_PROPERTY_IDENTIFIER => (Some(text(child, source)), Some(child)),
            sx::PAIR => {
                let name = property_key(child.child_by_field_name(sx::FIELD_KEY), source)?;
                let held = named_value(unwrapped(child.child_by_field_name(sx::FIELD_VALUE)));
                (Some(name), held)
            }
            sx::METHOD_DEFINITION => (
                property_key(child.child_by_field_name(sx::FIELD_NAME), source),
                None,
            ),
            _ => return None,
        };
        names.set(name?, held);
    }
    Some(names)
}

fn is_export_assignment(statement: Node<'_>) -> bool {
    children(statement)
        .iter()
        .any(|child| child.kind() == sx::EQUALS)
}

/// `_is_type_only_export`.
fn is_type_only_export(statement: Node<'_>) -> bool {
    for child in children(statement) {
        if child.kind() == sx::TYPE || kind_in(child, &TYPE_ONLY_DECLARATIONS) {
            return true;
        }
        if child.kind() == sx::EXPORT_CLAUSE {
            return named_children(child)
                .into_iter()
                .filter(|specifier| specifier.kind() == sx::EXPORT_SPECIFIER)
                .all(|specifier| {
                    children(specifier)
                        .iter()
                        .any(|part| part.kind() == sx::TYPE)
                });
        }
    }
    false
}

/// `_sequence`: the parts of `a, b, c` in the order they run.
fn sequence(expression: Node<'_>) -> Vec<Node<'_>> {
    let mut parts = Vec::new();
    let mut pending = vec![Some(expression)];
    while let Some(next) = pending.pop() {
        let mut node = unwrapped(next);
        while let Some(unary) = node.filter(|node| node.kind() == sx::UNARY_EXPRESSION) {
            node = unwrapped(unary.child_by_field_name(sx::FIELD_ARGUMENT));
        }
        let Some(node) = node else {
            continue;
        };
        if node.kind() == sx::SEQUENCE_EXPRESSION {
            let mut inner: Vec<Option<Node<'_>>> =
                named_children(node).into_iter().map(Some).collect();
            inner.reverse();
            pending.extend(inner);
        } else {
            parts.push(node);
        }
    }
    parts
}

/// `_supported_iife_body`: the body of a synchronous function called on
/// the spot.
fn supported_iife_body<'t>(call: Node<'t>, source: &[u8]) -> Option<Node<'t>> {
    if call.kind() != sx::CALL_EXPRESSION {
        return None;
    }
    let mut callee = unwrapped(call.child_by_field_name(sx::FIELD_FUNCTION));
    if let Some(member) = callee.filter(|callee| callee.kind() == sx::MEMBER_EXPRESSION) {
        let method = member.child_by_field_name(sx::FIELD_PROPERTY)?;
        if !INVOKE_METHODS.contains(&text(method, source).as_str()) {
            return None;
        }
        callee = unwrapped(member.child_by_field_name(sx::FIELD_OBJECT));
    }
    let callee = callee.filter(|callee| kind_in(*callee, &INVOKABLE))?;
    if children(callee)
        .iter()
        .any(|child| child.kind() == sx::ASYNC)
    {
        return None;
    }
    callee
        .child_by_field_name(sx::FIELD_BODY)
        .filter(|body| body.kind() == sx::STATEMENT_BLOCK)
}

/// `_is_invoked_on_the_spot`.
fn invoked_on_the_spot(function: Node<'_>, source: &[u8]) -> bool {
    if !kind_in(function, &INVOKABLE) {
        return false;
    }
    let (mut callee, mut holder) = outermost(function);
    if let Some(member) = holder.filter(|member| {
        member.kind() == sx::MEMBER_EXPRESSION
            && same(member.child_by_field_name(sx::FIELD_OBJECT), callee)
            && member
                .child_by_field_name(sx::FIELD_PROPERTY)
                .is_some_and(|property| INVOKE_METHODS.contains(&text(property, source).as_str()))
    }) {
        callee = member;
        holder = member.parent();
    }
    holder.is_some_and(|holder| {
        holder.kind() == sx::CALL_EXPRESSION
            && same(holder.child_by_field_name(sx::FIELD_FUNCTION), callee)
    })
}

/// `_is_deferred`: inside a function that runs later, if ever.
fn is_deferred(node: Node<'_>, source: &[u8]) -> bool {
    let mut current = node.parent();
    while let Some(here) = current {
        if kind_in(here, &FUNCTIONS) && !invoked_on_the_spot(here, source) {
            return true;
        }
        current = here.parent();
    }
    false
}

/// `_nearest_function`: the function whose `this` and `arguments` a node
/// sees.
fn nearest_function(node: Node<'_>) -> Option<Node<'_>> {
    let mut current = node.parent();
    while let Some(here) = current {
        if kind_in(here, &FUNCTIONS) && here.kind() != sx::ARROW_FUNCTION {
            return Some(here);
        }
        current = here.parent();
    }
    None
}

/// `_this_is_exports`.
fn this_is_exports(node: Node<'_>, source: &[u8]) -> bool {
    let Some(function) = nearest_function(node) else {
        return !is_call_receiver_argument(node, source);
    };
    if !invoked_on_the_spot(function, source) {
        return false;
    }
    let (_, holder) = outermost(function);
    holder.is_some_and(|holder| holder.kind() == sx::MEMBER_EXPRESSION)
}

/// `_is_call_receiver_argument`: the `this` handed to `(function () {}).call(this)`.
fn is_call_receiver_argument(node: Node<'_>, source: &[u8]) -> bool {
    let Some(arguments) = node.parent() else {
        return false;
    };
    let Some(call) = arguments
        .parent()
        .filter(|call| call.kind() == sx::CALL_EXPRESSION)
    else {
        return false;
    };
    let callee = unwrapped(call.child_by_field_name(sx::FIELD_FUNCTION));
    callee.is_some_and(|callee| callee.kind() == sx::MEMBER_EXPRESSION)
        && supported_iife_body(call, source).is_some()
        && same(arguments.named_child(0), node)
}

/// `_declared_here`.
fn declared_here(node: Node<'_>, source: &[u8]) -> Vec<String> {
    let mut found = Vec::new();
    if node.kind() == sx::VARIABLE_DECLARATOR
        || kind_in(node, &NAMED_DECLARATIONS)
        || kind_in(node, &CALLABLE_VALUES)
    {
        pattern_names(node.child_by_field_name(sx::FIELD_NAME), source, &mut found);
    } else if node.kind() == sx::IMPORT_STATEMENT {
        imported_names(node, source, &mut found);
    }
    found
}

/// `_hides_write`.
fn hides_write(node: Node<'_>, source: &[u8]) -> bool {
    match node.kind() {
        sx::WITH_STATEMENT => true,
        sx::CALL_EXPRESSION => node
            .child_by_field_name(sx::FIELD_FUNCTION)
            .is_some_and(|callee| bytes(callee, source) == EVAL),
        sx::RETURN_STATEMENT => !is_deferred(node, source),
        sx::THIS => this_is_exports(node, source),
        sx::IDENTIFIER if bytes(node, source) == ARGUMENTS => nearest_function(node).is_none(),
        _ => declared_here(node, source)
            .iter()
            .any(|name| name.as_bytes() == EXPORTS || name.as_bytes() == MODULE),
    }
}

/// `_load_time_nodes`: what runs while the module loads.
fn load_time_nodes<'t>(statement: Node<'t>, source: &[u8]) -> Vec<Node<'t>> {
    let mut found = Vec::new();
    let mut pending = vec![statement];
    while let Some(node) = pending.pop() {
        if kind_in(node, &FUNCTIONS) && !invoked_on_the_spot(node, source) {
            continue;
        }
        found.push(node);
        let mut next = named_children(node);
        next.reverse();
        pending.extend(next);
    }
    found
}

/// `_imported_names`.
fn imported_names(statement: Node<'_>, source: &[u8], out: &mut Vec<String>) {
    for clause in named_children(statement)
        .into_iter()
        .filter(|clause| matches!(clause.kind(), sx::IMPORT_CLAUSE | sx::IMPORT_REQUIRE_CLAUSE))
    {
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

/// `_is_require`: `require(...)`, or a property read off one.
fn is_require(value: Option<Node<'_>>, source: &[u8]) -> bool {
    let mut value = value;
    while let Some(here) = value.filter(|here| {
        here.kind() == sx::MEMBER_EXPRESSION || here.kind() == sx::SUBSCRIPT_EXPRESSION
    }) {
        value = unwrapped(here.child_by_field_name(sx::FIELD_OBJECT));
    }
    value
        .filter(|value| value.kind() == sx::CALL_EXPRESSION)
        .and_then(|call| call.child_by_field_name(sx::FIELD_FUNCTION))
        .is_some_and(|callee| bytes(callee, source) == REQUIRE)
}

/// `_value_kind`.
fn value_kind(value: Option<Node<'_>>, source: &[u8]) -> Kind {
    let value = unwrapped(value);
    if value.is_some_and(|value| kind_in(value, &CALLABLE_VALUES)) {
        return Kind::Callable;
    }
    if is_require(value, source) {
        Kind::Import
    } else {
        Kind::Value
    }
}

/// `_declarations`: what `node` declares, each top-level or not, by kind.
fn declarations(
    node: Node<'_>,
    root: Node<'_>,
    source: &[u8],
    out: &mut Vec<(String, Declaration)>,
) {
    let mut names = Vec::new();
    if node.kind() == sx::VARIABLE_DECLARATOR {
        let top = node
            .parent()
            .is_some_and(|statement| same(statement.parent(), root));
        let kind = value_kind(node.child_by_field_name(sx::FIELD_VALUE), source);
        pattern_names(node.child_by_field_name(sx::FIELD_NAME), source, &mut names);
        out.extend(
            names
                .into_iter()
                .map(|name| (name, Declaration { top, kind })),
        );
        return;
    }
    if node.kind() == sx::IMPORT_STATEMENT {
        let top = same(node.parent(), root);
        imported_names(node, source, &mut names);
        out.extend(names.into_iter().map(|name| {
            let kind = Kind::Import;
            (name, Declaration { top, kind })
        }));
        return;
    }
    if kind_in(node, &NAMED_DECLARATIONS) || kind_in(node, &CALLABLE_VALUES) {
        let top = kind_in(node, &NAMED_DECLARATIONS) && same(node.parent(), root);
        pattern_names(node.child_by_field_name(sx::FIELD_NAME), source, &mut names);
        let kind = Kind::Callable;
        out.extend(
            names
                .drain(..)
                .map(|name| (name, Declaration { top, kind })),
        );
    }
    bound_here(node, source, &mut names);
    let kind = Kind::Value;
    out.extend(
        names
            .into_iter()
            .map(|name| (name, Declaration { top: false, kind })),
    );
}

/// `_parameter_declarations` with `_bound_here`: a function's parameters, a
/// `catch` parameter, a declaring `for ... of` head.
fn bound_here(node: Node<'_>, source: &[u8], out: &mut Vec<String>) {
    if kind_in(node, &FUNCTIONS) {
        pattern_names(node.child_by_field_name(sx::FIELD_PARAMETER), source, out);
        pattern_names(node.child_by_field_name(sx::FIELD_PARAMETERS), source, out);
    } else if node.kind() == sx::CATCH_CLAUSE {
        pattern_names(node.child_by_field_name(sx::FIELD_PARAMETER), source, out);
    } else if node.kind() == sx::FOR_IN_STATEMENT
        && node.child_by_field_name(sx::FIELD_KIND).is_some()
    {
        pattern_names(node.child_by_field_name(sx::FIELD_LEFT), source, out);
    }
}

/// `_written_names`.
fn written_names(target: Option<Node<'_>>, source: &[u8], out: &mut Vec<String>) {
    let Some(target) = unwrapped(target) else {
        return;
    };
    if target.kind() == sx::IDENTIFIER {
        let name = text(target, source);
        if !name.is_empty() {
            out.push(name);
        }
    } else if kind_in(target, &PATTERNS) {
        pattern_names(Some(target), source, out);
    }
}

/// `_rebinds_module_name`: a `var` or function declared in a module-level
/// block, which binds the module's own name.
fn rebinds_module_name(node: Node<'_>, root: Node<'_>) -> bool {
    let declares = [
        sx::VARIABLE_DECLARATION,
        sx::FUNCTION_DECLARATION,
        sx::GENERATOR_FUNCTION_DECLARATION,
    ];
    if same(node.parent(), root) || !kind_in(node, &declares) {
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

/// `_reassigned_names`: names written after their declaration.
fn reassigned_names(node: Node<'_>, root: Node<'_>, source: &[u8], out: &mut Vec<String>) {
    if kind_in(node, &ASSIGNMENTS) {
        written_names(node.child_by_field_name(sx::FIELD_LEFT), source, out);
    } else if node.kind() == sx::UPDATE_EXPRESSION {
        written_names(node.child_by_field_name(sx::FIELD_ARGUMENT), source, out);
    } else if node.kind() == sx::FOR_IN_STATEMENT
        && node.child_by_field_name(sx::FIELD_KIND).is_none()
    {
        written_names(node.child_by_field_name(sx::FIELD_LEFT), source, out);
    } else if rebinds_module_name(node, root) {
        if node.kind() == sx::VARIABLE_DECLARATION {
            declarator_names(node, source, out);
        } else {
            pattern_names(node.child_by_field_name(sx::FIELD_NAME), source, out);
        }
    }
}

/// `_is_written`: assigned, updated, deleted, or bound by a `for` head or
/// a pattern.
fn is_written(node: Node<'_>) -> bool {
    let (mut child, mut parent) = outermost(node);
    while let Some(pattern) = parent.filter(|parent| kind_in(*parent, &PATTERNS)) {
        let non_target = (matches!(
            pattern.kind(),
            sx::ASSIGNMENT_PATTERN | sx::OBJECT_ASSIGNMENT_PATTERN
        ) && !same(pattern.child_by_field_name(sx::FIELD_LEFT), child))
            || (pattern.kind() == sx::PAIR_PATTERN
                && !same(pattern.child_by_field_name(sx::FIELD_VALUE), child));
        if non_target {
            return false;
        }
        child = pattern;
        parent = pattern.parent();
    }
    let Some(parent) = parent else {
        return false;
    };
    if kind_in(parent, &ASSIGNMENTS) || parent.kind() == sx::FOR_IN_STATEMENT {
        return same(parent.child_by_field_name(sx::FIELD_LEFT), child);
    }
    if parent.kind() == sx::UPDATE_EXPRESSION {
        return true;
    }
    parent.kind() == sx::UNARY_EXPRESSION
        && parent
            .child_by_field_name(sx::FIELD_OPERATOR)
            .is_some_and(|operator| operator.kind() == sx::DELETE)
}

/// `_is_callee`.
fn is_callee(node: Node<'_>) -> bool {
    let (callee, holder) = outermost(node);
    holder.is_some_and(|holder| {
        holder.kind() == sx::CALL_EXPRESSION
            && same(holder.child_by_field_name(sx::FIELD_FUNCTION), callee)
    })
}

/// `_is_read`: a property read, `typeof`, or an equality test.
fn is_read(alias: Node<'_>, source: &[u8]) -> bool {
    let Some(parent) = alias.parent() else {
        return false;
    };
    match parent.kind() {
        sx::MEMBER_EXPRESSION | sx::SUBSCRIPT_EXPRESSION => {
            if !same(parent.child_by_field_name(sx::FIELD_OBJECT), alias) {
                return false;
            }
            !is_written(parent) && !(is_callee(parent) && !is_deferred(parent, source))
        }
        sx::UNARY_EXPRESSION => parent
            .child_by_field_name(sx::FIELD_OPERATOR)
            .is_some_and(|operator| operator.kind() == sx::TYPEOF),
        sx::BINARY_EXPRESSION => parent
            .child_by_field_name(sx::FIELD_OPERATOR)
            .is_some_and(|operator| kind_in(operator, &EQUALITY)),
        _ => false,
    }
}

/// One module's tree, read for its CommonJS publications (`_Module`, with
/// sloppy code's block rules).
struct Module<'t> {
    root: Node<'t>,
    source: &'t [u8],
    bound: RefCell<HashMap<Key, HashSet<String>>>,
    declared: RefCell<Option<(HashMap<String, Vec<Declaration>>, HashSet<String>)>>,
}

impl<'t> Module<'t> {
    fn new(root: Node<'t>, source: &'t [u8]) -> Self {
        Module {
            root,
            source,
            bound: RefCell::new(HashMap::new()),
            declared: RefCell::new(None),
        }
    }

    fn is_root(&self, node: Node<'_>) -> bool {
        node.id() == self.root.id()
    }

    /// `_names_bound_by`.
    fn binds(&self, scope: Node<'_>, name: &str) -> bool {
        let mut bound = self.bound.borrow_mut();
        let names = bound.entry(key(scope)).or_insert_with(|| {
            let mut names = Vec::new();
            declared_names(scope, false, self.source, &mut names);
            names.into_iter().collect()
        });
        names.contains(name)
    }

    /// `is_shadowed`: a scope inside the module binds the name.
    fn is_shadowed(&self, identifier: Node<'_>) -> bool {
        let name = text(identifier, self.source);
        let mut scope = identifier.parent();
        while let Some(here) = scope.filter(|here| !self.is_root(*here)) {
            if kind_in(here, &SCOPES) && self.binds(here, &name) {
                return true;
            }
            scope = here.parent();
        }
        false
    }

    fn is_exports_target(&self, target: Node<'_>) -> bool {
        exports_base(target, self.source).is_some_and(|base| !self.is_shadowed(base))
    }

    /// `chain`: the targets `a = b = value` assigns, outermost first, and
    /// the value; None unless every target is the module's exports.
    fn chain(&self, head: Node<'t>) -> Option<(Vec<Node<'t>>, Option<Node<'t>>)> {
        let mut targets = Vec::new();
        let mut node = Some(head);
        while let Some(here) = node.filter(|here| here.kind() == sx::ASSIGNMENT_EXPRESSION) {
            let target = unwrapped(here.child_by_field_name(sx::FIELD_LEFT))
                .filter(|target| self.is_exports_target(*target))?;
            targets.push(target);
            node = unwrapped(here.child_by_field_name(sx::FIELD_RIGHT));
        }
        Some((targets, node))
    }

    /// `_is_object_call`: `Object.assign(<exports>, ...)` or
    /// `Object.defineProperty(<exports>, 'X', ...)`.
    fn is_object_call(&self, call: Node<'_>) -> bool {
        let callee = call.child_by_field_name(sx::FIELD_FUNCTION);
        let arguments = arguments(call);
        let (Some(callee), Some(first)) = (callee, arguments.first()) else {
            return false;
        };
        let Some(target) = unwrapped(Some(*first)) else {
            return false;
        };
        if !is_exports_object(Some(target), self.source) || !self.is_exports_target(target) {
            return false;
        }
        let callee = bytes(callee, self.source);
        callee == OBJECT_ASSIGN
            || (callee == OBJECT_DEFINE_PROPERTY
                && arguments.len() > 1
                && string_content(unwrapped(Some(arguments[1])), self.source).is_some())
    }

    fn is_publication(&self, node: Node<'_>) -> bool {
        if node.kind() == sx::ASSIGNMENT_EXPRESSION {
            let target = unwrapped(node.child_by_field_name(sx::FIELD_LEFT));
            return target.is_some_and(|target| {
                !is_bare_exports(Some(target), self.source) && self.is_exports_target(target)
            });
        }
        node.kind() == sx::CALL_EXPRESSION && self.is_object_call(node)
    }

    /// `publishes_at_load`: any publication runs while the module loads.
    fn publishes_at_load(&self) -> bool {
        for statement in children(self.root) {
            if statement.kind() == sx::EXPORT_STATEMENT {
                if is_export_assignment(statement) {
                    return true;
                }
            } else if contains(bytes(statement, self.source), EXPORTS)
                && load_time_nodes(statement, self.source)
                    .into_iter()
                    .any(|node| self.is_publication(node))
            {
                return true;
            }
        }
        false
    }

    /// `_allow_value`: `module.exports = exports` names the exports object
    /// as a whole value.
    fn allow_value(&self, publication: Node<'_>, allowed: &mut HashSet<Key>) {
        if let Some(value) = final_value(publication) {
            if is_exports_object(Some(value), self.source) && self.is_exports_target(value) {
                allowed.insert(key(value));
            }
        }
    }

    fn publication(&self, expression: Node<'t>, allowed: &mut HashSet<Key>) -> Option<Node<'t>> {
        let mut expression = expression;
        if expression.kind() == sx::CALL_EXPRESSION {
            let callee = expression.child_by_field_name(sx::FIELD_FUNCTION);
            let arguments = arguments(expression);
            if callee.is_some_and(|callee| bytes(callee, self.source) == OBJECT_FREEZE)
                && arguments.len() == 1
            {
                expression = unwrapped(Some(arguments[0])).unwrap_or(expression);
            } else if self.is_object_call(expression) {
                let target = unwrapped(arguments.first().copied()).unwrap_or(expression);
                allowed.insert(key(target));
                return Some(expression);
            }
        }
        if expression.kind() != sx::ASSIGNMENT_EXPRESSION {
            return None;
        }
        let (targets, _) = self.chain(expression)?;
        for target in targets {
            allowed.insert(key(alias_of(target, self.source)));
        }
        self.allow_value(expression, allowed);
        Some(expression)
    }

    /// `_collect`: a statement's publications, and the bodies of the
    /// functions it calls on the spot.
    fn collect(
        &self,
        statement: Node<'t>,
        found: &mut Vec<Node<'t>>,
        allowed: &mut HashSet<Key>,
    ) -> Vec<Node<'t>> {
        if statement.kind() == sx::EXPORT_STATEMENT {
            if same(statement.parent(), self.root) && is_export_assignment(statement) {
                found.push(statement);
                self.allow_value(statement, allowed);
            }
            return Vec::new();
        }
        let Some(expression) = statement
            .named_child(0)
            .filter(|_| statement.kind() == sx::EXPRESSION_STATEMENT)
        else {
            return Vec::new();
        };
        let mut bodies = Vec::new();
        for part in sequence(expression) {
            if let Some(body) = supported_iife_body(part, self.source) {
                bodies.push(body);
            } else if let Some(publication) = self.publication(part, allowed) {
                found.push(publication);
            }
        }
        bodies
    }

    /// `_alias_reference`: `exports`, `module.exports` or `module`, as the
    /// module's own.
    fn alias_reference(&self, node: Node<'t>) -> Option<Node<'t>> {
        if !kind_in(node, &NAME_TYPES) {
            return None;
        }
        let spelled = bytes(node, self.source);
        if (spelled != EXPORTS && spelled != MODULE) || self.is_shadowed(node) {
            return None;
        }
        if spelled == MODULE {
            if let Some(parent) = node.parent().filter(|parent| {
                parent.kind() == sx::MEMBER_EXPRESSION
                    && same(parent.child_by_field_name(sx::FIELD_OBJECT), node)
            }) {
                let property = parent.child_by_field_name(sx::FIELD_PROPERTY);
                return property
                    .filter(|property| bytes(*property, self.source) == EXPORTS)
                    .map(|_| parent);
            }
        }
        Some(node)
    }

    /// `publications`: the modelled publications in the order they run, or
    /// None when the module writes its exports some other way.
    fn publications(&self) -> Option<Vec<Node<'t>>> {
        let everything = subtree(self.root);
        if everything
            .iter()
            .any(|node| hides_write(*node, self.source))
        {
            return None;
        }
        let mut found = Vec::new();
        let mut allowed = HashSet::new();
        let mut containers = vec![self.root];
        while let Some(container) = containers.pop() {
            for statement in named_children(container) {
                let bodies = self.collect(statement, &mut found, &mut allowed);
                containers.extend(bodies);
            }
        }
        let only_reads = everything.into_iter().all(|node| {
            self.alias_reference(node)
                .is_none_or(|alias| allowed.contains(&key(alias)) || is_read(alias, self.source))
        });
        if !only_reads {
            return None;
        }
        found.sort_by_key(Node::start_byte);
        Some(found)
    }

    /// `resolve`: the top-level binding a published value certainly names.
    fn resolve(&self, value: Node<'_>) -> Option<(String, bool)> {
        let name = text(value, self.source);
        if !kind_in(value, &NAME_TYPES) || name.is_empty() || self.is_shadowed(value) {
            return None;
        }
        let mut declared = self.declared.borrow_mut();
        let (declarations, reassigned) = declared.get_or_insert_with(|| {
            let mut found: Vec<(String, Declaration)> = Vec::new();
            let mut written: Vec<String> = Vec::new();
            for node in subtree(self.root) {
                declarations(node, self.root, self.source, &mut found);
                reassigned_names(node, self.root, self.source, &mut written);
            }
            let mut by_name: HashMap<String, Vec<Declaration>> = HashMap::new();
            for (name, declaration) in found {
                by_name.entry(name).or_default().push(declaration);
            }
            (by_name, written.into_iter().collect())
        });
        let found = declarations
            .get(&name)
            .map(Vec::as_slice)
            .unwrap_or_default();
        let tops: Vec<&Declaration> = found.iter().filter(|declaration| declaration.top).collect();
        if tops.len() != 1 || reassigned.contains(&name) {
            return None;
        }
        let imported = tops[0].kind == Kind::Import;
        let rivals: &[Kind] = if imported {
            &[Kind::Import]
        } else {
            &[Kind::Import, Kind::Callable]
        };
        if found
            .iter()
            .any(|declaration| !declaration.top && rivals.contains(&declaration.kind))
        {
            return None;
        }
        Some((name, imported))
    }
}

fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    haystack
        .windows(needle.len())
        .any(|window| window == needle)
}

/// What `module.exports` holds once the modelled publications have run
/// (`_Exports`): `module.exports` and `exports` are references to objects,
/// a chain fixes each target's object before assigning the innermost first.
struct Exports<'m, 't> {
    module: &'m Module<'t>,
    objects: Vec<Names<'t>>,
    module_ref: usize,
    exports_ref: usize,
}

impl<'m, 't> Exports<'m, 't> {
    fn new(module: &'m Module<'t>) -> Self {
        Exports {
            module,
            objects: vec![Names::default()],
            module_ref: 0,
            exports_ref: 0,
        }
    }

    fn apply(&mut self, publication: Node<'t>) {
        if publication.kind() == sx::EXPORT_STATEMENT {
            // TypeScript's `export = value` is `module.exports = value`.
            self.module_ref = self.object_of(final_value(publication));
        } else if publication.kind() == sx::CALL_EXPRESSION {
            self.call(publication);
        } else {
            self.assign(publication);
        }
    }

    fn assign(&mut self, head: Node<'t>) {
        let Some((targets, value)) = self.module.chain(head) else {
            return;
        };
        let source = self.module.source;
        let owners: Vec<Option<usize>> = targets.iter().map(|target| self.owner(*target)).collect();
        let mut held: Option<usize> = None;
        for (target, owner) in targets.iter().rev().zip(owners.into_iter().rev()) {
            if let Some(owner) = owner {
                self.set(
                    owner,
                    export_name(Some(*target), source),
                    named_value(value),
                );
                continue;
            }
            let object = match held {
                Some(object) => object,
                None => {
                    let object = self.object_of(value);
                    held = Some(object);
                    object
                }
            };
            if is_module_exports(Some(*target), source) {
                self.module_ref = object;
            } else {
                self.exports_ref = object;
            }
        }
    }

    fn call(&mut self, call: Node<'t>) {
        let source = self.module.source;
        let callee = call.child_by_field_name(sx::FIELD_FUNCTION);
        let arguments = arguments(call);
        let (Some(owner), Some(callee)) =
            (self.owner_of(unwrapped(arguments.first().copied())), callee)
        else {
            return;
        };
        if bytes(callee, source) == OBJECT_DEFINE_PROPERTY {
            let name = string_content(unwrapped(arguments.get(1).copied()), source);
            self.set(owner, name, None);
            return;
        }
        for argument in arguments.iter().skip(1) {
            match object_names(unwrapped(Some(*argument)), source) {
                None => self.objects[owner].clear(),
                Some(names) => {
                    for (name, value) in names.entries {
                        self.set(owner, Some(name), value);
                    }
                }
            }
        }
    }

    /// The object a value evaluates to: the one `module.exports` or
    /// `exports` holds, else a new one holding an object literal's names,
    /// or under `=` the binding the value names, which a `require` of the
    /// whole module reads.
    fn object_of(&mut self, value: Option<Node<'t>>) -> usize {
        if is_exports_object(value, self.module.source) {
            if let Some(owner) = self.owner_of(value) {
                return owner;
            }
        }
        let mut names = object_names(value, self.module.source).unwrap_or_default();
        if let Some(binding) = named_value(value) {
            names.set(ASSIGNED.to_owned(), Some(binding));
        }
        self.objects.push(names);
        self.objects.len() - 1
    }

    fn owner(&self, target: Node<'_>) -> Option<usize> {
        export_name(Some(target), self.module.source)?;
        self.owner_of(unwrapped(target.child_by_field_name(sx::FIELD_OBJECT)))
    }

    fn owner_of(&self, reference: Option<Node<'_>>) -> Option<usize> {
        if is_module_exports(reference, self.module.source) {
            return Some(self.module_ref);
        }
        is_bare_exports(reference, self.module.source).then_some(self.exports_ref)
    }

    fn set(&mut self, owner: usize, name: Option<String>, value: Option<Node<'t>>) {
        if let Some(name) = name {
            self.objects[owner].set(name, value);
        }
    }
}

/// `is_commonjs_module`: no value export statement, and a publication
/// that runs while the module loads.
fn is_commonjs_module(module: &Module<'_>) -> bool {
    let has_value_export = children(module.root).into_iter().any(|statement| {
        statement.kind() == sx::EXPORT_STATEMENT
            && !is_export_assignment(statement)
            && !is_type_only_export(statement)
    });
    !has_value_export && module.publishes_at_load()
}

/// Whether the module at `root` publishes its values through CommonJS alone.
pub fn is_commonjs(root: Node<'_>, source: &[u8]) -> bool {
    is_commonjs_module(&Module::new(root, source))
}

/// What a CommonJS module publishes under each name, with the binding each
/// stands for; None for a module that is not CommonJS, whose export table
/// its export statements fill alone.
pub fn published(root: Node<'_>, source: &[u8]) -> Option<Vec<Published>> {
    let module = Module::new(root, source);
    if !is_commonjs_module(&module) {
        return None;
    }
    let Some(publications) = module.publications() else {
        return Some(Vec::new());
    };
    let mut exports = Exports::new(&module);
    for publication in publications {
        exports.apply(publication);
    }
    let published = exports.objects[exports.module_ref]
        .entries
        .iter()
        .filter_map(|(name, value)| {
            let (binding, imported) = module.resolve((*value)?)?;
            Some(Published {
                name: name.clone(),
                binding,
                imported,
            })
        })
        .collect();
    Some(published)
}

#[cfg(test)]
mod tests;
