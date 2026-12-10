//! What one Go file declares, read from its tree as Python's pass 2 reads
//! it (docs/reports/PHASE3_GO.md, section 3, stage 4): its free functions,
//! each with its first result's type name; its types, each labelled as
//! `class_ingest/node_type.py` labels it, an interface with the types it
//! embeds and its methods; and its receiver methods, which the fold places
//! under their receiver type once every file's types are known (stage 6).
//!
//! The file's functions come in the order the function query captures them,
//! then its types in the order the class query does: each query captures
//! its node kinds wherever the tree holds them, sorted by where they start
//! and end, which for these kinds, never nested in one another, is the
//! tree's own order. Text is decoded as Python decodes it, invalid UTF-8
//! replaced, and stripped where Python strips it.

use std::borrow::Cow;

use tree_sitter::Node;

use super::syntax::{
    ARRAY_TYPE, CHANNEL_TYPE, FIELD_BODY, FIELD_NAME, FIELD_PACKAGE, FIELD_PARAMETERS,
    FIELD_RECEIVER, FIELD_RESULT, FIELD_TYPE, FUNCTION_DECLARATION, FUNCTION_TYPE, GENERIC_TYPE,
    IDENTIFIER, INTERFACE_TYPE, MAP_TYPE, METHOD_DECLARATION, METHOD_ELEM, PARAMETER_DECLARATION,
    PARAMETER_LIST, POINTER_TYPE, QUALIFIED_TYPE, SLICE_TYPE, SOURCE_FILE, STRUCT_TYPE, TYPE_ALIAS,
    TYPE_ELEM, TYPE_IDENTIFIER, TYPE_SPEC, VARIADIC_PARAMETER_DECLARATION,
};
use crate::engine::ignore::python_str::strip;

#[cfg(test)]
mod tests;

/// What a variadic parameter's type is written after (`cs.LANG_ELLIPSIS`).
const ELLIPSIS: &str = "...";
/// Between a package and a name in a qualified type.
const DOT: char = '.';

/// The label a type declaration registers under.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Label {
    Class,
    Interface,
    Type,
}

impl Label {
    /// The label's name in the graph (`NodeType`'s value).
    pub fn name(self) -> &'static str {
        match self {
            Label::Class => "Class",
            Label::Interface => "Interface",
            Label::Type => "Type",
        }
    }
}

/// Where a definition starts: its line from 1 and its column in bytes, as
/// `start_point` gives them to Python.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Start {
    pub line: usize,
    pub col: usize,
}

fn start_of(node: Node<'_>) -> Start {
    let point = node.start_position();
    Start {
        line: point.row + 1,
        col: point.column,
    }
}

/// A method's parameter and result types as declared, one per parameter or
/// result (`a, b int` declares two), as `go_ifaces.signature` reads them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Signature {
    pub params: Vec<String>,
    pub results: Vec<String>,
}

/// A free function: its name, where it starts, and the name of its first
/// result's type (`extract_first_return_type_name`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Function {
    pub name: String,
    pub start: Start,
    pub first_return: Option<String>,
}

/// A method: an interface's method spec, or a receiver method.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Method {
    pub name: String,
    pub start: Start,
    pub signature: Signature,
}

/// An interface's elements: the types it embeds, as written (`Reader`,
/// `io.Writer`, a type-set term), and its methods.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Interface {
    pub embeds: Vec<String>,
    pub methods: Vec<Method>,
}

/// A type declaration: its name, where it starts, its label, and its
/// interface's elements when it declares one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TypeDecl {
    pub name: String,
    pub start: Start,
    pub label: Label,
    pub interface: Option<Interface>,
}

/// A receiver method and the name of its receiver's type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Receiver {
    pub receiver_type: String,
    pub method: Method,
}

/// Everything a file declares, in the order Python registers it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Declarations {
    pub functions: Vec<Function>,
    pub types: Vec<TypeDecl>,
    pub receivers: Vec<Receiver>,
}

/// The text of `node`, invalid UTF-8 replaced.
fn text<'a>(node: Node<'_>, source: &'a [u8]) -> Cow<'a, str> {
    String::from_utf8_lossy(&source[node.byte_range()])
}

/// `node.text` is truthy: the node spans at least one byte.
fn has_text(node: Node<'_>) -> bool {
    node.end_byte() > node.start_byte()
}

/// The text of the `name` field when it has any (`_generic_get_name`,
/// `extract_class_name`, `_resolve_method_name`: a Go declaration's name is
/// its `name` field).
fn field_name(node: Node<'_>, source: &[u8]) -> Option<String> {
    node.child_by_field_name(FIELD_NAME)
        .filter(|name| has_text(*name))
        .map(|name| text(name, source).into_owned())
}

/// `_text`: a node's text stripped, empty for no node.
fn stripped_text(node: Option<Node<'_>>, source: &[u8]) -> String {
    node.map(|node| strip(&text(node, source)).to_owned())
        .unwrap_or_default()
}

/// Every node of a kind in `kinds` in the tree, in its order.
fn nodes_of<'t>(root: Node<'t>, kinds: &[&str]) -> Vec<Node<'t>> {
    let mut found = Vec::new();
    let mut cursor = root.walk();
    let mut descend = true;
    loop {
        let node = cursor.node();
        if descend && kinds.contains(&node.kind()) {
            found.push(node);
        }
        if descend && cursor.goto_first_child() {
            continue;
        }
        if cursor.goto_next_sibling() {
            descend = true;
            continue;
        }
        if !cursor.goto_parent() {
            break;
        }
        descend = false;
    }
    found
}

/// The named children of `node` of `kind`.
fn named_children_of<'t>(node: Node<'t>, kind: &str) -> Vec<Node<'t>> {
    let mut cursor = node.walk();
    node.named_children(&mut cursor)
        .filter(|child| child.kind() == kind)
        .collect()
}

/// How many children of `node`, named or not, are identifiers: the names a
/// parameter declaration declares.
fn identifiers(node: Node<'_>) -> usize {
    let mut cursor = node.walk();
    node.children(&mut cursor)
        .filter(|child| child.kind() == IDENTIFIER)
        .count()
}

/// Whether a function the function query captured is a class's method
/// (`is_method_node`): a type declaration is met above it before the file
/// or a function with a body. Never so in a file the parser reads whole.
fn under_a_type(node: Node<'_>) -> bool {
    let mut current = node.parent();
    while let Some(ancestor) = current {
        match ancestor.kind() {
            SOURCE_FILE => return false,
            TYPE_SPEC | TYPE_ALIAS => return true,
            FUNCTION_DECLARATION | METHOD_DECLARATION
                if ancestor.child_by_field_name(FIELD_BODY).is_some() =>
            {
                return false;
            }
            _ => {}
        }
        current = ancestor.parent();
    }
    false
}

/// `type_identifier_text`: the first type identifier with text, depth
/// first, so `*T` and `T[P]` name `T`.
fn type_identifier_text(node: Node<'_>, source: &[u8]) -> Option<String> {
    if node.kind() == TYPE_IDENTIFIER && has_text(node) {
        return Some(text(node, source).into_owned());
    }
    let mut cursor = node.walk();
    let children: Vec<Node<'_>> = node.children(&mut cursor).collect();
    children
        .into_iter()
        .find_map(|child| type_identifier_text(child, source))
}

/// `extract_receiver_type_name`: the type of the receiver's first
/// parameter declaration that has one.
fn receiver_type_name(node: Node<'_>, source: &[u8]) -> Option<String> {
    let receiver = node.child_by_field_name(FIELD_RECEIVER)?;
    let mut cursor = receiver.walk();
    let params: Vec<Node<'_>> = receiver.children(&mut cursor).collect();
    params
        .into_iter()
        .filter(|param| param.kind() == PARAMETER_DECLARATION)
        .find_map(|param| param.child_by_field_name(FIELD_TYPE))
        .and_then(|type_node| type_identifier_text(type_node, source))
}

/// `_qualified_type_text`: `package.name` from the two fields.
fn qualified_type_text(node: Node<'_>, source: &[u8]) -> Option<String> {
    let package = node.child_by_field_name(FIELD_PACKAGE)?;
    let name = node.child_by_field_name(FIELD_NAME)?;
    Some(format!("{}{DOT}{}", text(package, source), text(name, source)))
}

/// `_return_type_identifier`: a type name, a pointer to one or a generic
/// base, never a container's element.
fn return_type_identifier(node: Node<'_>, source: &[u8]) -> Option<String> {
    match node.kind() {
        SLICE_TYPE | ARRAY_TYPE | MAP_TYPE | CHANNEL_TYPE | FUNCTION_TYPE => None,
        TYPE_IDENTIFIER if has_text(node) => Some(text(node, source).into_owned()),
        QUALIFIED_TYPE => qualified_type_text(node, source),
        POINTER_TYPE | GENERIC_TYPE => {
            let mut cursor = node.walk();
            let children: Vec<Node<'_>> = node.children(&mut cursor).collect();
            children
                .into_iter()
                .find_map(|child| return_type_identifier(child, source))
        }
        _ => None,
    }
}

/// `_first_return_identifier`: a qualified type keeps its whole text; a
/// pointer is read through its first named child.
fn first_return_identifier(node: Node<'_>, source: &[u8]) -> Option<String> {
    match node.kind() {
        QUALIFIED_TYPE => Some(text(node, source).into_owned()),
        POINTER_TYPE => node
            .named_child(0)
            .and_then(|child| first_return_identifier(child, source)),
        _ => return_type_identifier(node, source),
    }
}

/// `extract_first_return_type_name`: the type of a function's first
/// result.
fn first_return_type(node: Node<'_>, source: &[u8]) -> Option<String> {
    let result = node.child_by_field_name(FIELD_RESULT)?;
    if result.kind() != PARAMETER_LIST {
        return first_return_identifier(result, source);
    }
    let mut cursor = result.walk();
    let params: Vec<Node<'_>> = result.children(&mut cursor).collect();
    let first = params
        .into_iter()
        .find(|param| param.kind() == PARAMETER_DECLARATION)?;
    first
        .child_by_field_name(FIELD_TYPE)
        .and_then(|type_node| first_return_identifier(type_node, source))
}

/// Whether a parameter list's child declares parameters.
fn declares(node: Node<'_>) -> bool {
    matches!(
        node.kind(),
        PARAMETER_DECLARATION | VARIADIC_PARAMETER_DECLARATION
    )
}

/// `go_ifaces.signature`: the parameters as the type facts read them (a
/// variadic one's type after `...`), the results as `declared_types` does.
fn signature(node: Node<'_>, source: &[u8]) -> Signature {
    let mut params = Vec::new();
    if let Some(list) = node.child_by_field_name(FIELD_PARAMETERS) {
        let mut cursor = list.walk();
        for child in list.named_children(&mut cursor).filter(|child| declares(*child)) {
            let mut type_text = stripped_text(child.child_by_field_name(FIELD_TYPE), source);
            if child.kind() == VARIADIC_PARAMETER_DECLARATION {
                type_text = format!("{ELLIPSIS}{type_text}");
            }
            let count = identifiers(child).max(1);
            params.extend(std::iter::repeat_n(type_text, count));
        }
    }
    let mut results = Vec::new();
    if let Some(result) = node.child_by_field_name(FIELD_RESULT) {
        if result.kind() != PARAMETER_LIST {
            results.push(stripped_text(Some(result), source));
        } else {
            let mut cursor = result.walk();
            for child in result
                .named_children(&mut cursor)
                .filter(|child| declares(*child))
            {
                let type_text = stripped_text(child.child_by_field_name(FIELD_TYPE), source);
                let count = identifiers(child).max(1);
                results.extend(std::iter::repeat_n(type_text, count));
            }
        }
    }
    Signature { params, results }
}

/// A method spec or receiver method, when it has a name
/// (`_resolve_method_name`).
fn method(node: Node<'_>, source: &[u8]) -> Option<Method> {
    Some(Method {
        name: field_name(node, source)?,
        start: start_of(node),
        signature: signature(node, source),
    })
}

/// The label of a type declaration by the type it names
/// (`_go_type_node_type`).
fn label(node: Node<'_>) -> Label {
    match node.child_by_field_name(FIELD_TYPE).map(|underlying| underlying.kind()) {
        Some(STRUCT_TYPE) => Label::Class,
        Some(INTERFACE_TYPE) => Label::Interface,
        _ => Label::Type,
    }
}

/// An interface's elements (`embedded_types`, `interface_methods`).
fn interface(node: Node<'_>, source: &[u8]) -> Option<Interface> {
    let underlying = node
        .child_by_field_name(FIELD_TYPE)
        .filter(|underlying| underlying.kind() == INTERFACE_TYPE)?;
    let embeds = named_children_of(underlying, TYPE_ELEM)
        .into_iter()
        .map(|element| text(element, source).into_owned())
        .filter(|written| !written.is_empty())
        .collect();
    let methods = named_children_of(underlying, METHOD_ELEM)
        .into_iter()
        .filter_map(|spec| method(spec, source))
        .collect();
    Some(Interface { embeds, methods })
}

/// What the file whose tree is rooted at `root` declares.
pub fn declarations(root: Node<'_>, source: &[u8]) -> Declarations {
    let mut found = Declarations::default();
    let types = nodes_of(root, &[TYPE_SPEC, TYPE_ALIAS]);
    let has_types = !types.is_empty();
    for node in nodes_of(root, &[FUNCTION_DECLARATION, METHOD_DECLARATION]) {
        if has_types && under_a_type(node) {
            continue;
        }
        if node.kind() == METHOD_DECLARATION && node.child_by_field_name(FIELD_RECEIVER).is_some()
        {
            if let Some(receiver_type) = receiver_type_name(node, source) {
                if let Some(method) = method(node, source) {
                    found.receivers.push(Receiver {
                        receiver_type,
                        method,
                    });
                }
                continue;
            }
        }
        if let Some(name) = field_name(node, source) {
            found.functions.push(Function {
                name,
                start: start_of(node),
                first_return: first_return_type(node, source),
            });
        }
    }
    for node in types {
        let Some(name) = field_name(node, source) else {
            continue;
        };
        found.types.push(TypeDecl {
            name,
            start: start_of(node),
            label: label(node),
            interface: interface(node, source),
        });
    }
    found
}
