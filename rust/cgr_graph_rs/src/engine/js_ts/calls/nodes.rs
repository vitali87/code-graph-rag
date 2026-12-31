//! What the call pass asks of a JS/TS syntax tree beyond its fields: the
//! helpers of `codebase_rag/parsers/js_ts/utils.py` the type inference and
//! the resolver read names, receivers and declarations with.

use std::collections::BTreeSet;

use tree_sitter::Node;

use super::file::File;
use crate::engine::go::extract::{children, named_children, text};
use crate::engine::js_ts::extract::kind_in;
use crate::engine::js_ts::syntax as sx;

/// Between a qualified name's parts (`cs.SEPARATOR_DOT`).
pub const DOT: char = '.';

/// The node kinds whose bodies own their locals and returns
/// (`cs.JS_TS_FUNCTION_NODES`, `_JS_NESTED_CALLABLE_TYPES`).
pub const CALLABLES: [&str; 6] = [
    sx::FUNCTION_DECLARATION,
    sx::GENERATOR_FUNCTION_DECLARATION,
    sx::GENERATOR_FUNCTION,
    sx::FUNCTION_EXPRESSION,
    sx::ARROW_FUNCTION,
    sx::METHOD_DEFINITION,
];
/// Function declarations, hoisted to what holds them
/// (`_JS_HOISTED_DECLARATIONS`).
pub const HOISTED: [&str; 2] = [sx::FUNCTION_DECLARATION, sx::GENERATOR_FUNCTION_DECLARATION];
/// Class declarations, scoped like `let` (`_CLASS_DECLARATIONS`,
/// `_JS_BLOCK_SCOPED_DECLARATIONS`).
pub const CLASS_DECLARATIONS: [&str; 2] = [sx::CLASS_DECLARATION, sx::ABSTRACT_CLASS_DECLARATION];
/// Every class (`_JS_CLASS_NODE_TYPES`).
pub const CLASSES: [&str; 3] = [
    sx::CLASS_DECLARATION,
    sx::ABSTRACT_CLASS_DECLARATION,
    sx::CLASS,
];
/// The expressions that bind their own name only inside themselves
/// (`_JS_SELF_NAMED_EXPRESSIONS`).
pub const SELF_NAMED: [&str; 3] = [sx::FUNCTION_EXPRESSION, sx::GENERATOR_FUNCTION, sx::CLASS];
/// The function values a declarator or a pair names
/// (`cs.JS_PAIR_FUNCTION_VALUE_TYPES`).
pub const FUNCTION_VALUES: [&str; 3] = [
    sx::ARROW_FUNCTION,
    sx::FUNCTION_EXPRESSION,
    sx::GENERATOR_FUNCTION,
];
/// Casts, transparent to the value they hold (`cs.TS_CAST_WRAPPER_TYPES`).
pub const CASTS: [&str; 3] = [
    sx::AS_EXPRESSION,
    sx::SATISFIES_EXPRESSION,
    sx::NON_NULL_EXPRESSION,
];
/// What a receiver passes through without changing its type
/// (`cs.TS_TYPE_KEEPING_WRAPPERS`).
const TYPE_KEEPING_WRAPPERS: [&str; 3] = [
    sx::PARENTHESIZED_EXPRESSION,
    sx::NON_NULL_EXPRESSION,
    sx::SATISFIES_EXPRESSION,
];
/// Statements that wrap a declaration without opening a scope
/// (`_DECLARATION_WRAPPERS`).
const DECLARATION_WRAPPERS: [&str; 3] = [
    sx::EXPORT_STATEMENT,
    sx::AMBIENT_DECLARATION,
    sx::EXPRESSION_STATEMENT,
];
/// Those and the statements that declare variables (`_BINDING_WRAPPERS`).
const BINDING_WRAPPERS: [&str; 5] = [
    sx::EXPORT_STATEMENT,
    sx::AMBIENT_DECLARATION,
    sx::EXPRESSION_STATEMENT,
    sx::LEXICAL_DECLARATION,
    sx::VARIABLE_DECLARATION,
];
/// What may hold a class on its name's path (`_CLASS_PATH_HOLDERS`).
const CLASS_PATH_HOLDERS: [&str; 7] = [
    sx::CLASS_DECLARATION,
    sx::ABSTRACT_CLASS_DECLARATION,
    sx::INTERNAL_MODULE,
    sx::MODULE,
    sx::FUNCTION_DECLARATION,
    sx::GENERATOR_FUNCTION_DECLARATION,
    sx::METHOD_DEFINITION,
];
/// What that path passes through without a segment (`_PATH_TRANSPARENT`).
const PATH_TRANSPARENT: [&str; 5] = [
    sx::EXPORT_STATEMENT,
    sx::AMBIENT_DECLARATION,
    sx::EXPRESSION_STATEMENT,
    sx::STATEMENT_BLOCK,
    sx::CLASS_BODY,
];
/// What binds a name read as a type (`_TYPE_BINDINGS`).
const TYPE_BINDINGS: [&str; 5] = [
    sx::CLASS_DECLARATION,
    sx::ABSTRACT_CLASS_DECLARATION,
    sx::INTERFACE_DECLARATION,
    sx::TYPE_ALIAS_DECLARATION,
    sx::ENUM_DECLARATION,
];
/// What binds a name read as a value (`_VALUE_BINDINGS`).
const VALUE_BINDINGS: [&str; 7] = [
    sx::CLASS_DECLARATION,
    sx::ABSTRACT_CLASS_DECLARATION,
    sx::FUNCTION_DECLARATION,
    sx::GENERATOR_FUNCTION_DECLARATION,
    sx::VARIABLE_DECLARATOR,
    sx::ENUM_DECLARATION,
    sx::INTERNAL_MODULE,
];
/// The patterns whose every named child is a binding target
/// (`_JS_TS_PATTERN_CONTAINERS`).
const PATTERN_CONTAINERS: [&str; 4] = [
    sx::OBJECT_PATTERN,
    sx::ARRAY_PATTERN,
    sx::REST_PATTERN,
    sx::FORMAL_PARAMETERS,
];
/// The class members that hold a value.
pub const FIELDS: [&str; 2] = [sx::PUBLIC_FIELD_DEFINITION, sx::FIELD_DEFINITION];
/// The functions whose `this` is not their surroundings'
/// (`_JS_THIS_REBINDING_FUNC_TYPES`).
pub const REBINDING: [&str; 4] = [
    sx::FUNCTION_DECLARATION,
    sx::GENERATOR_FUNCTION_DECLARATION,
    sx::GENERATOR_FUNCTION,
    sx::FUNCTION_EXPRESSION,
];
/// The type texts that name no member of a union (`cs.TS_NULLISH_TYPE_TEXTS`).
const NULLISH_TYPES: [&str; 2] = ["null", "undefined"];

/// Whether a type written in a union adds no member to it.
pub fn is_nullish(node: Node<'_>, source: &[u8]) -> bool {
    NULLISH_TYPES.contains(&text(node, source).as_str())
}

/// `safe_decode_text(node.child_by_field_name(field))`.
pub fn field_text(node: Node<'_>, field: &str, source: &[u8]) -> Option<String> {
    node.child_by_field_name(field)
        .map(|held| text(held, source))
}

/// The same when it holds any text.
pub fn field_name(node: Node<'_>, field: &str, source: &[u8]) -> Option<String> {
    field_text(node, field, source).filter(|name| !name.is_empty())
}

/// The node's text when it has any.
pub fn name_of(node: Node<'_>, source: &[u8]) -> Option<String> {
    Some(text(node, source)).filter(|name| !name.is_empty())
}

/// The named children a walk down goes on into: a node without named
/// children holds nothing the walks look for.
pub fn inner_children(node: Node<'_>) -> Vec<Node<'_>> {
    named_children(node)
        .into_iter()
        .filter(|child| child.named_child_count() > 0)
        .collect()
}

/// The first named child that is no comment.
pub fn first_value(node: Node<'_>) -> Option<Node<'_>> {
    named_children(node)
        .into_iter()
        .find(|child| child.kind() != sx::COMMENT)
}

/// `is_static_member`: whether a class member is written `static`.
pub fn is_static_member(member: Node<'_>) -> bool {
    children(member)
        .into_iter()
        .any(|child| child.kind() == sx::STATIC)
}

/// `receiver_operand`: the expression under the wrappers that keep its type.
pub fn receiver_operand(node: Option<Node<'_>>) -> Option<Node<'_>> {
    let mut node = node;
    while let Some(here) = node.filter(|here| kind_in(*here, &TYPE_KEEPING_WRAPPERS)) {
        node = first_value(here);
    }
    node
}

/// `unparenthesized`: the expression under any parentheses.
pub fn unparenthesized(node: Option<Node<'_>>) -> Option<Node<'_>> {
    let mut node = node;
    while let Some(here) = node.filter(|here| here.kind() == sx::PARENTHESIZED_EXPRESSION) {
        node = here.named_child(0);
    }
    node
}

/// `extract_method_call`: `a?.b!.m` as `a.b.m`, a receiver that is no name
/// as it is written.
pub fn method_call(member: Node<'_>, source: &[u8]) -> Option<String> {
    let mut parts: Vec<String> = Vec::new();
    let mut member = member;
    while member.kind() == sx::MEMBER_EXPRESSION {
        let property = field_name(member, sx::FIELD_PROPERTY, source)?;
        let object = member.child_by_field_name(sx::FIELD_OBJECT);
        let receiver = receiver_operand(object)?;
        parts.push(property);
        if receiver.kind() == sx::MEMBER_EXPRESSION {
            member = receiver;
            continue;
        }
        let named = kind_in(
            receiver,
            &[sx::IDENTIFIER, sx::THIS, sx::SUPER, sx::CALL_EXPRESSION],
        );
        let root = if named { receiver } else { object? };
        parts.push(name_of(root, source)?);
        parts.reverse();
        return Some(parts.join("."));
    }
    None
}

/// `constructor_of`: what a `new` constructs, under any parentheses or
/// casts when that is a name or a member path, else as it is written.
pub fn constructor_of(new: Node<'_>) -> Option<Node<'_>> {
    let written = new.child_by_field_name(sx::FIELD_CONSTRUCTOR);
    let mut current = written;
    while let Some(here) =
        current.filter(|here| kind_in(*here, &CASTS) || here.kind() == sx::PARENTHESIZED_EXPRESSION)
    {
        current = first_value(here);
    }
    current
        .filter(|here| kind_in(*here, &[sx::IDENTIFIER, sx::MEMBER_EXPRESSION]))
        .or(written)
}

/// `extract_constructor_name`: the plain name a `new` constructs.
pub fn constructor_name(new: Node<'_>, source: &[u8]) -> Option<String> {
    if new.kind() != sx::NEW_EXPRESSION {
        return None;
    }
    let constructor = constructor_of(new)?;
    (constructor.kind() == sx::IDENTIFIER)
        .then(|| name_of(constructor, source))
        .flatten()
}

/// `js_ts_pattern_names`: the names a binding target binds, sorted. A
/// default's right side, a computed key and a pair's key read the scope
/// around it.
pub fn pattern_names(target: Node<'_>, source: &[u8]) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    let mut pending = vec![target];
    while let Some(node) = pending.pop() {
        match node.kind() {
            sx::IDENTIFIER | sx::SHORTHAND_PROPERTY_IDENTIFIER_PATTERN => {
                names.extend(name_of(node, source));
            }
            sx::ASSIGNMENT_PATTERN | sx::OBJECT_ASSIGNMENT_PATTERN => {
                pending.extend(node.child_by_field_name(sx::FIELD_LEFT));
            }
            sx::PAIR_PATTERN => pending.extend(node.child_by_field_name(sx::FIELD_VALUE)),
            _ => match node.child_by_field_name(sx::FIELD_PATTERN) {
                Some(pattern) => pending.push(pattern),
                None if kind_in(node, &PATTERN_CONTAINERS) => pending.extend(named_children(node)),
                None => {}
            },
        }
    }
    names
}

/// The one member of a union that is no `null` or `undefined`
/// (`_single_non_nullish_member`).
pub fn single_member<'t>(union: Node<'t>, source: &[u8]) -> Option<Node<'t>> {
    let mut members = named_children(union)
        .into_iter()
        .filter(|member| !NULLISH_TYPES.contains(&text(*member, source).as_str()));
    let first = members.next()?;
    members.next().is_none().then_some(first)
}

/// `annotated_parameter_types`: each plainly named, annotated parameter with
/// the type name a member call dispatches on.
pub fn annotated_parameters(parameters: Node<'_>, source: &[u8]) -> Vec<(String, String)> {
    named_children(parameters)
        .into_iter()
        .filter(|parameter| {
            kind_in(
                *parameter,
                &[sx::REQUIRED_PARAMETER, sx::OPTIONAL_PARAMETER],
            )
        })
        .filter_map(|parameter| {
            let pattern = parameter
                .child_by_field_name(sx::FIELD_PATTERN)
                .filter(|pattern| pattern.kind() == sx::IDENTIFIER)?;
            let annotation = parameter.child_by_field_name(sx::FIELD_TYPE)?;
            let written = dispatch_type_name(annotation.named_child(0)?, source)?;
            Some((name_of(pattern, source)?, written))
        })
        .collect()
}

/// `_dispatch_type_name`: `Repo`, the head of `Repo<T>`, or the one other
/// member of `Repo | undefined`.
fn dispatch_type_name(written: Node<'_>, source: &[u8]) -> Option<String> {
    let mut written = written;
    if written.kind() == sx::UNION_TYPE {
        written = single_member(written, source)?;
    }
    if written.kind() == sx::GENERIC_TYPE {
        written = written.child_by_field_name(sx::FIELD_NAME)?;
    }
    (written.kind() == sx::TYPE_IDENTIFIER)
        .then(|| name_of(written, source))
        .flatten()
}

/// `_declared_name`: a declaration's name, `declare module "x"`'s as its
/// string spells it.
pub fn declared_name(node: Node<'_>, source: &[u8]) -> Option<String> {
    let name = node.child_by_field_name(sx::FIELD_NAME)?;
    let fragment = named_children(name)
        .into_iter()
        .find(|child| child.kind() == sx::STRING_FRAGMENT);
    Some(text(fragment.unwrap_or(name), source))
}

/// `_exported_declaration`: what an `export` declares, else the statement.
pub fn exported_declaration(node: Node<'_>) -> Node<'_> {
    if node.kind() == sx::EXPORT_STATEMENT {
        return node
            .child_by_field_name(sx::FIELD_DECLARATION)
            .unwrap_or(node);
    }
    node
}

/// Each declaration among a scope's own statements, in source order, under
/// the wrappers that open no scope.
fn scope_declarations<'t>(scope: Node<'t>, wrappers: &[&str]) -> Vec<Node<'t>> {
    let mut found = Vec::new();
    let mut pending = named_children(scope);
    pending.reverse();
    while let Some(node) = pending.pop() {
        if kind_in(node, wrappers) {
            let mut inner = named_children(node);
            inner.reverse();
            pending.extend(inner);
        } else {
            found.push(node);
        }
    }
    found
}

/// `_scope_member` with the declaration wrappers: the first declaration of
/// `name` of the wanted kinds among a scope's own statements.
fn scope_member<'t>(
    scope: Node<'t>,
    name: &str,
    wanted: &[&str],
    source: &[u8],
) -> Option<Node<'t>> {
    scope_declarations(scope, &DECLARATION_WRAPPERS)
        .into_iter()
        .find(|node| {
            kind_in(*node, wanted) && declared_name(*node, source).as_deref() == Some(name)
        })
}

/// What a block's own statements bind, by name: each declaration of a value
/// or a type, in source order.
pub fn block_bindings<'t>(block: Node<'t>, source: &[u8]) -> Vec<(String, Node<'t>)> {
    scope_declarations(block, &BINDING_WRAPPERS)
        .into_iter()
        .filter(|node| kind_in(*node, &TYPE_BINDINGS) || kind_in(*node, &VALUE_BINDINGS))
        .filter_map(|node| Some((declared_name(node, source)?, node)))
        .collect()
}

/// `enclosing_type_declaration`: what a type name read at `site` binds to
/// below module level, a type parameter included.
pub fn enclosing_type<'t>(file: &File<'t>, site: Node<'t>, name: &str) -> Option<Node<'t>> {
    enclosing(file, site, name, &TYPE_BINDINGS, true)
}

/// `enclosing_value_declaration`: the nearest enclosing block's own value
/// declaration of a name read at `site`, below module level.
pub fn enclosing_value<'t>(file: &File<'t>, site: Node<'t>, name: &str) -> Option<Node<'t>> {
    enclosing(file, site, name, &VALUE_BINDINGS, false)
}

fn enclosing<'t>(
    file: &File<'t>,
    site: Node<'t>,
    name: &str,
    kinds: &[&str],
    type_parameters: bool,
) -> Option<Node<'t>> {
    let mut current = file.parent(site);
    while let Some(here) = current.filter(|here| here.kind() != sx::PROGRAM) {
        if here.kind() == sx::STATEMENT_BLOCK {
            if let Some(found) = file.block_member(here, name, kinds) {
                return Some(found);
            }
        }
        if type_parameters {
            if let Some(found) = type_parameter(here, name, file.source) {
                return Some(found);
            }
        }
        current = file.parent(here);
    }
    None
}

/// `_type_parameter`: a declaration's own type parameter of the name.
fn type_parameter<'t>(node: Node<'t>, name: &str, source: &[u8]) -> Option<Node<'t>> {
    let parameters = node.child_by_field_name(sx::FIELD_TYPE_PARAMETERS)?;
    named_children(parameters)
        .into_iter()
        .find(|parameter| declared_name(*parameter, source).as_deref() == Some(name))
}

/// `declaring_block`: the block a declaration's name is bound in.
pub fn declaring_block<'t>(file: &File<'t>, declaration: Node<'t>) -> Option<Node<'t>> {
    let mut current = file.parent(declaration);
    while let Some(here) = current.filter(|here| here.kind() != sx::STATEMENT_BLOCK) {
        current = file.parent(here);
    }
    current
}

/// `class_qn_path`: a class declaration's segments below its module; None
/// for anything else, or when what holds it has no name a qualified name
/// carries.
pub fn class_qn_path<'t>(file: &File<'t>, declaration: Node<'t>) -> Option<Vec<String>> {
    if !kind_in(declaration, &CLASS_DECLARATIONS) {
        return None;
    }
    let mut path = Vec::new();
    let mut current = Some(declaration);
    while let Some(here) = current.filter(|here| here.kind() != sx::PROGRAM) {
        if kind_in(here, &CLASS_PATH_HOLDERS) {
            path.push(declared_name(here, file.source).filter(|name| !name.is_empty())?);
        } else if !kind_in(here, &PATH_TRANSPARENT) {
            return None;
        }
        current = file.parent(here);
    }
    path.reverse();
    Some(path)
}

/// `find_class_body_at`: the body of the class a path of segments below the
/// module names, each segment read in the scope before it alone.
pub fn class_body_at<'t>(root: Node<'t>, path: &[&str], source: &[u8]) -> Option<Node<'t>> {
    let mut scope = root;
    for (at, name) in path.iter().enumerate() {
        let wanted: &[&str] = if at + 1 == path.len() {
            &CLASS_DECLARATIONS
        } else {
            &CLASS_PATH_HOLDERS
        };
        scope = scope_member(scope, name, wanted, source)?.child_by_field_name(sx::FIELD_BODY)?;
    }
    Some(scope)
}

/// `find_method_in_ast`: the first `method_name` in the body of the file's
/// first `class` declaration of the name.
pub fn method_of_class<'t>(
    root: Node<'t>,
    class_name: &str,
    method_name: &str,
    source: &[u8],
) -> Option<Node<'t>> {
    let class = preorder(root).find(|node| {
        node.kind() == sx::CLASS_DECLARATION
            && field_name(*node, sx::FIELD_NAME, source).as_deref() == Some(class_name)
    })?;
    named_children(class.child_by_field_name(sx::FIELD_BODY)?)
        .into_iter()
        .find(|member| {
            member.kind() == sx::METHOD_DEFINITION
                && field_name(*member, sx::FIELD_NAME, source).as_deref() == Some(method_name)
        })
}

/// `_method_in_body`: a class body's method of the name, static or not.
pub fn method_in_body<'t>(
    body: Node<'t>,
    method_name: &str,
    is_static: bool,
    source: &[u8],
) -> Option<Node<'t>> {
    named_children(body).into_iter().find(|member| {
        member.kind() == sx::METHOD_DEFINITION
            && field_text(*member, sx::FIELD_NAME, source).as_deref() == Some(method_name)
            && is_static_member(*member) == is_static
    })
}

/// The named nodes at and under `root`, in source order, on a stack of the
/// walk's own.
pub fn preorder(root: Node<'_>) -> Preorder<'_> {
    Preorder {
        pending: vec![root],
    }
}

pub struct Preorder<'t> {
    pending: Vec<Node<'t>>,
}

impl<'t> Iterator for Preorder<'t> {
    type Item = Node<'t>;

    fn next(&mut self) -> Option<Node<'t>> {
        let node = self.pending.pop()?;
        let mut inner = named_children(node);
        inner.reverse();
        self.pending.extend(inner);
        Some(node)
    }
}

/// The named nodes at and under `root` as Python's walks on a stack meet
/// them: a node, then what is under its last child, back to its first.
pub fn from_the_end(root: Node<'_>) -> impl Iterator<Item = Node<'_>> {
    let mut pending = vec![root];
    std::iter::from_fn(move || {
        let node = pending.pop()?;
        pending.extend(named_children(node));
        Some(node)
    })
}
