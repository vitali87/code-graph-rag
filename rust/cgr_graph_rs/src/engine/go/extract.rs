//! Stage 4 for one Go file (docs/reports/PHASE3_GO.md, section 3): what
//! pass 2 registers from it, read off its tree as the definition processor
//! reads it, before the fold names its module.
//!
//! Python finds a file's definitions with a query (`(function_declaration)`,
//! `(method_declaration)`, `(type_spec)`, `(type_alias)`,
//! `(import_declaration)`), which matches a node of those kinds anywhere in
//! the tree, inside one the parser recovered from an error too, and sorts
//! each kind's matches by start and end byte. The walk here visits every
//! node the same way, with a stack of its own, so no nesting can overflow a
//! worker's. Pass 2 then registers, file by file:
//!
//! - the imports (`_parse_go_import_spec`): each spec's local name, or for
//!   `import . "p"` a `.`-prefixed one, and the path as written, which the
//!   engine maps through the module paths afterwards (`imports`);
//! - the functions (`_ingest_all_functions`): every declaration but a
//!   method with a receiver type, which waits for stage 6, with its first
//!   result (`extract_first_return_type_name`);
//! - the types (`_process_class_node`): a struct as Class, an interface as
//!   Interface, any other as Type, each followed by its interface's method
//!   specs (`_ingest_go_interface_methods`) with their signatures.
//!
//! A Go qualified name has no scope parts: a type declared in a function
//! body is the module's too, as Python names it.

use tree_sitter::Node;

use super::builds::Expr;
use super::syntax::{
    ARRAY_TYPE, CALL_EXPRESSION, CHANNEL_TYPE, DOT, FIELD_BODY, FIELD_FUNCTION, FIELD_NAME,
    FIELD_PACKAGE, FIELD_PARAMETERS, FIELD_RECEIVER, FIELD_RESULT, FIELD_TYPE,
    FUNCTION_DECLARATION, FUNCTION_TYPE, GENERIC_TYPE, IDENTIFIER, IMPORT_DECLARATION, IMPORT_SPEC,
    IMPORT_SPEC_LIST, INTERFACE_TYPE, INTERPRETED_STRING_LITERAL, MAP_TYPE, METHOD_DECLARATION,
    METHOD_ELEM, PACKAGE_CLAUSE, PACKAGE_IDENTIFIER, PARAMETER_DECLARATION, PARAMETER_LIST,
    PARENTHESIZED_EXPRESSION, POINTER_TYPE, QUALIFIED_TYPE, SLICE_TYPE, SOURCE_FILE, STRUCT_TYPE,
    TYPE_ALIAS, TYPE_ELEM, TYPE_IDENTIFIER, TYPE_SPEC, VARIADIC_PARAMETER_DECLARATION,
};
use crate::engine::ignore::python_str::strip;
use crate::engine::merge::{Definition, Label, Parents, TypeLocation};

/// What `str.strip('"')` takes off an import path's literal.
const QUOTE: char = '"';
/// Between an import path's parts.
const PATH_SEPARATOR: char = '/';
/// Before a variadic parameter's type in its signature (`cs.LANG_ELLIPSIS`).
const ELLIPSIS: &str = "...";
/// A result type a chained call cannot land on its element through
/// (`cs.TS_GO_CONTAINER_TYPES`).
const CONTAINER_TYPES: [&str; 5] = [
    SLICE_TYPE,
    ARRAY_TYPE,
    MAP_TYPE,
    CHANNEL_TYPE,
    FUNCTION_TYPE,
];
/// The name Python gives a declaration with none (`cs.PREFIX_ANONYMOUS`,
/// `cs.PREFIX_IIFE`, `cs.PREFIX_FUNC`, `cs.PREFIX_IIFE_DIRECT`): a parse
/// recovered from an error can leave a `func` its name.
const ANONYMOUS: &str = "anonymous_";
const IIFE_FUNC: &str = "iife_func_";
const IIFE_DIRECT: &str = "iife_direct_";
/// The fields a nameless declaration's name is looked for in besides
/// `name` (`cs.NAME_FIELDS`).
const NAME_FIELDS: [&str; 3] = ["identifier", "name", "id"];

/// A Go method's parameter and result types as declared, one per name
/// (`GoSignature` without the shadowed names, which the link adds).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Signature {
    pub params: Vec<String>,
    pub results: Vec<String>,
}

/// A method declared with a receiver type, placed at stage 6 once every
/// type of its package is registered (`_DeferredGoMethod`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Receiver {
    /// Its name; None when the declaration has no `name` field, which
    /// registers nothing.
    pub name: Option<String>,
    /// The receiver's type name, pointers and type arguments unwrapped.
    pub receiver_type: String,
    pub line: usize,
    pub column: usize,
    pub signature: Signature,
}

/// An import as written: its local name and its path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WrittenImport {
    pub local: String,
    pub path: String,
}

/// Go's own facts of a file, which its summary carries beside the
/// definitions: the package clause, each method spec's signature and each
/// free function's first result (by the definition's place in the file's
/// list), each interface's embedded types as written
/// (`go_ifaces.embedded_types`), the receiver methods stage 6 places, and
/// the file's build constraint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GoFile {
    pub package: Option<String>,
    pub signatures: Vec<(usize, Signature)>,
    pub first_results: Vec<(usize, String)>,
    pub interfaces: Vec<(usize, Vec<String>)>,
    pub receivers: Vec<Receiver>,
    pub constraint: Expr,
}

/// What one Go file declares, before its module is named: with its types'
/// positions, which the type checker's facts name them by.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Extracted {
    pub definitions: Vec<Definition>,
    pub parents: Vec<Parents>,
    pub imports: Vec<WrittenImport>,
    pub type_locations: Vec<TypeLocation>,
    pub go: GoFile,
}

/// The file's definitions, imports and Go facts, read from its tree as
/// pass 2 reads them; `constraint` is its build constraint, read apart.
pub fn extract(root: Node<'_>, source: &[u8], constraint: Expr) -> Extracted {
    let found = Found::walk(root);
    let mut extracted = Extracted {
        definitions: Vec::new(),
        parents: Vec::new(),
        imports: found
            .imports
            .iter()
            .flat_map(|node| import_specs(*node))
            .filter_map(|spec| written_import(spec, source))
            .collect(),
        type_locations: Vec::new(),
        go: GoFile {
            package: package_clause(root, source),
            signatures: Vec::new(),
            first_results: Vec::new(),
            interfaces: Vec::new(),
            receivers: Vec::new(),
            constraint,
        },
    };
    let has_types = !found.types.is_empty();
    for function in &found.functions {
        extracted.function(*function, source, has_types);
    }
    for type_node in &found.types {
        extracted.type_declaration(*type_node, source);
    }
    extracted
}

/// The nodes a file's query captures, each kind sorted by start and end
/// byte (`sorted_captures`).
struct Found<'t> {
    functions: Vec<Node<'t>>,
    types: Vec<Node<'t>>,
    imports: Vec<Node<'t>>,
}

impl<'t> Found<'t> {
    fn walk(root: Node<'t>) -> Found<'t> {
        let mut found = Found {
            functions: Vec::new(),
            types: Vec::new(),
            imports: Vec::new(),
        };
        let mut stack = vec![root];
        while let Some(node) = stack.pop() {
            match node.kind() {
                FUNCTION_DECLARATION | METHOD_DECLARATION => found.functions.push(node),
                TYPE_SPEC | TYPE_ALIAS => found.types.push(node),
                IMPORT_DECLARATION => found.imports.push(node),
                _ => {}
            }
            stack.extend(children(node).into_iter().rev());
        }
        for nodes in [&mut found.functions, &mut found.types, &mut found.imports] {
            nodes.sort_by_key(|node| (node.start_byte(), node.end_byte()));
        }
        found
    }
}

impl Extracted {
    /// A function or method declaration, as `_ingest_all_functions` takes
    /// it: a method with a receiver type waits; the rest register as
    /// functions, with their first result.
    fn function(&mut self, node: Node<'_>, source: &[u8], has_types: bool) {
        if has_types && inside_a_type(node) {
            return;
        }
        let (line, column) = start(node);
        if node.kind() == METHOD_DECLARATION && node.child_by_field_name(FIELD_RECEIVER).is_some() {
            if let Some(receiver_type) = receiver_type_name(node, source) {
                self.go.receivers.push(Receiver {
                    name: node
                        .child_by_field_name(FIELD_NAME)
                        .map(|name| text(name, source)),
                    receiver_type,
                    line,
                    column,
                    signature: signature(node, source),
                });
                return;
            }
        }
        let (scope, name) = function_name(node, source);
        let index = self.definitions.len();
        self.definitions.push(Definition {
            name,
            scope,
            label: Label::Function,
            line,
            column,
            container: None,
            per_file: false,
        });
        if let Some(first) = first_result(node, source).filter(|first| !first.is_empty()) {
            self.go.first_results.push((index, first));
        }
    }

    /// A `type_spec` or `type_alias`, as `_process_class_node` takes it,
    /// with its interface's method specs after it.
    fn type_declaration(&mut self, node: Node<'_>, source: &[u8]) {
        let Some(name) = node
            .child_by_field_name(FIELD_NAME)
            .filter(|name| !name.byte_range().is_empty())
        else {
            return;
        };
        let underlying = node.child_by_field_name(FIELD_TYPE);
        let label = match underlying.map(|node| node.kind()) {
            Some(STRUCT_TYPE) => Label::Class,
            Some(INTERFACE_TYPE) => Label::Interface,
            _ => Label::Type,
        };
        let index = self.definitions.len();
        let (line, column) = start(node);
        self.definitions.push(Definition {
            name: text(name, source),
            scope: Vec::new(),
            label,
            line,
            column,
            container: None,
            per_file: false,
        });
        // Every class's parents are assigned at its ingest; a Go type's
        // are none until the interface link records an interface's embeds.
        self.parents.push(Parents {
            definition: index,
            parents: Vec::new(),
        });
        // A type_spec starts at its name token, the position the type
        // checker's facts name the type by (`_record_type_location`).
        self.type_locations.push(TypeLocation {
            definition: index,
            line,
            column,
        });
        let Some(interface) = underlying.filter(|node| node.kind() == INTERFACE_TYPE) else {
            return;
        };
        self.go
            .interfaces
            .push((index, embedded_types(interface, source)));
        for method in named_children(interface) {
            if method.kind() != METHOD_ELEM {
                continue;
            }
            let Some(method_name) = method.child_by_field_name(FIELD_NAME) else {
                continue;
            };
            let (line, column) = start(method);
            self.go
                .signatures
                .push((self.definitions.len(), signature(method, source)));
            self.definitions.push(Definition {
                name: text(method_name, source),
                scope: Vec::new(),
                label: Label::Method,
                line,
                column,
                container: Some(index),
                per_file: true,
            });
        }
    }
}

/// Every element of an interface that is no method spec, as written
/// (`embedded_types`): an embedded interface (`Reader`, `io.Writer`), or a
/// type-set term (`~int | ~string`) that makes it a constraint.
fn embedded_types(interface: Node<'_>, source: &[u8]) -> Vec<String> {
    named_children(interface)
        .into_iter()
        .filter(|child| child.kind() == TYPE_ELEM)
        .map(|child| text(child, source))
        .filter(|written| !written.is_empty())
        .collect()
}

/// A node's start: its line from 1 and its byte column from 0.
fn start(node: Node<'_>) -> (usize, usize) {
    let point = node.start_position();
    (point.row + 1, point.column)
}

/// A node's text, each bad UTF-8 sequence replaced (`safe_decode_text`).
pub fn text(node: Node<'_>, source: &[u8]) -> String {
    String::from_utf8_lossy(&source[node.byte_range()]).into_owned()
}

/// A node's text with Python's whitespace stripped, or "" for none
/// (`_text`, `_type_text`).
fn stripped(node: Option<Node<'_>>, source: &[u8]) -> String {
    node.map(|node| strip(&text(node, source)).to_owned())
        .unwrap_or_default()
}

fn children(node: Node<'_>) -> Vec<Node<'_>> {
    let mut cursor = node.walk();
    node.children(&mut cursor).collect()
}

fn named_children(node: Node<'_>) -> Vec<Node<'_>> {
    let mut cursor = node.walk();
    node.named_children(&mut cursor).collect()
}

/// The file's `package` clause (`extract_package_name`), when it names one.
fn package_clause(root: Node<'_>, source: &[u8]) -> Option<String> {
    named_children(root)
        .into_iter()
        .filter(|child| child.kind() == PACKAGE_CLAUSE)
        .find_map(|clause| {
            named_children(clause)
                .into_iter()
                .find(|ident| ident.kind() == PACKAGE_IDENTIFIER)
        })
        .map(|ident| text(ident, source))
        .filter(|clause| !clause.is_empty())
}

/// The specs of an `import` declaration, a parenthesised list's included.
fn import_specs(declaration: Node<'_>) -> Vec<Node<'_>> {
    let mut specs = Vec::new();
    for child in children(declaration) {
        match child.kind() {
            IMPORT_SPEC => specs.push(child),
            IMPORT_SPEC_LIST => specs.extend(
                children(child)
                    .into_iter()
                    .filter(|spec| spec.kind() == IMPORT_SPEC),
            ),
            _ => {}
        }
    }
    specs
}

/// An import spec as `_parse_go_import_spec` reads it: its local name (the
/// alias, else the path's last part; `.`-prefixed for a dot import) and
/// its path, when it has one.
fn written_import(spec: Node<'_>, source: &[u8]) -> Option<WrittenImport> {
    let mut alias: Option<String> = None;
    let mut path: Option<String> = None;
    let mut dot = false;
    for child in children(spec) {
        match child.kind() {
            PACKAGE_IDENTIFIER => alias = Some(text(child, source)),
            DOT => dot = true,
            INTERPRETED_STRING_LITERAL => {
                path = Some(text(child, source).trim_matches(QUOTE).to_owned());
            }
            _ => {}
        }
    }
    let path = path.filter(|path| !path.is_empty())?;
    let package = match alias {
        Some(alias) if !alias.is_empty() => alias,
        _ => path
            .rsplit(PATH_SEPARATOR)
            .next()
            .unwrap_or_default()
            .to_owned(),
    };
    let local = if dot {
        format!("{DOT_KEY}{package}")
    } else {
        package
    };
    Some(WrittenImport { local, path })
}

/// Between a qualified type's package and name, and before the key a dot
/// import binds its package under, a name no identifier can be.
const DOT_KEY: char = '.';
/// Between the line and column an anonymous function's name spells.
const POSITION_SEPARATOR: char = '_';

/// A function declaration's name and the scope parts between its module
/// and it: its `name` field's text and none, or, where a recovered parse
/// left it no name, the anonymous name Python gives it under the
/// declarations around it (`_resolve_generic_function`).
fn function_name(node: Node<'_>, source: &[u8]) -> (Vec<String>, String) {
    let named = NAME_FIELDS.iter().find_map(|field| {
        node.child_by_field_name(field)
            .filter(|name| !name.byte_range().is_empty())
    });
    if let Some(name) = named {
        return (Vec::new(), text(name, source));
    }
    (
        nested_parts(node, source).unwrap_or_default(),
        anonymous_name(node),
    )
}

/// Whether a type declaration encloses `node` before any function body
/// does (`is_method_node`): a function a recovered parse put inside a type
/// is skipped, in a file that declares a type.
fn inside_a_type(node: Node<'_>) -> bool {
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

/// `_generate_anonymous_function_name`.
fn anonymous_name(node: Node<'_>) -> String {
    let point = node.start_position();
    let at = format!("{}{POSITION_SEPARATOR}{}", point.row, point.column);
    let Some(parent) = node.parent() else {
        return format!("{ANONYMOUS}{at}");
    };
    let callee_of = |call: Node<'_>, callee: Node<'_>| {
        call.kind() == CALL_EXPRESSION && call.child_by_field_name(FIELD_FUNCTION) == Some(callee)
    };
    if parent.kind() == PARENTHESIZED_EXPRESSION
        && parent
            .parent()
            .is_some_and(|grandparent| callee_of(grandparent, parent))
    {
        return format!("{IIFE_FUNC}{at}");
    }
    if callee_of(parent, node) {
        return format!("{IIFE_DIRECT}{at}");
    }
    format!("{ANONYMOUS}{at}")
}

/// The enclosing declarations' names an anonymous function's qualified
/// name runs through (`_collect_ancestor_path_parts`), outermost first;
/// None where an enclosing type makes it the module's.
fn nested_parts(node: Node<'_>, source: &[u8]) -> Option<Vec<String>> {
    let mut parts = Vec::new();
    let mut current = node.parent();
    while let Some(ancestor) = current.filter(|ancestor| ancestor.kind() != SOURCE_FILE) {
        match ancestor.kind() {
            FUNCTION_DECLARATION | METHOD_DECLARATION | TYPE_SPEC | TYPE_ALIAS => {
                let is_type = matches!(ancestor.kind(), TYPE_SPEC | TYPE_ALIAS);
                if is_type && !inside_a_function_of(node, ancestor) {
                    return None;
                }
                let name = ancestor
                    .child_by_field_name(FIELD_NAME)
                    .map(|name| text(name, source))
                    .filter(|name| !name.is_empty());
                parts.extend(name);
            }
            _ => {}
        }
        current = ancestor.parent();
    }
    parts.reverse();
    Some(parts)
}

/// Whether a function boundary lies between `node` and `ancestor`
/// (`_is_nested_within_class_member`).
fn inside_a_function_of(node: Node<'_>, ancestor: Node<'_>) -> bool {
    let mut current = node.parent();
    while let Some(between) = current.filter(|between| *between != ancestor) {
        if matches!(between.kind(), FUNCTION_DECLARATION | METHOD_DECLARATION) {
            return true;
        }
        current = between.parent();
    }
    false
}

/// The receiver's type name (`extract_receiver_type_name`): that of the
/// receiver list's first declaration with a type.
fn receiver_type_name(node: Node<'_>, source: &[u8]) -> Option<String> {
    let receiver = node.child_by_field_name(FIELD_RECEIVER)?;
    children(receiver)
        .into_iter()
        .filter(|param| param.kind() == PARAMETER_DECLARATION)
        .find_map(|param| param.child_by_field_name(FIELD_TYPE))
        .and_then(|type_node| type_identifier_text(type_node, source))
}

/// The first type identifier in a type, depth first
/// (`type_identifier_text`): `*T`, `T[K]` and `pkg.T` name `T`.
fn type_identifier_text(type_node: Node<'_>, source: &[u8]) -> Option<String> {
    let mut stack = vec![type_node];
    while let Some(node) = stack.pop() {
        if node.kind() == TYPE_IDENTIFIER && !node.byte_range().is_empty() {
            return Some(text(node, source));
        }
        stack.extend(children(node).into_iter().rev());
    }
    None
}

/// A declaration's first result type's name, for typing `v, err := f()`
/// (`extract_first_return_type_name`): a qualified `pkg.T` keeps its
/// qualifier, and a container type names nothing.
fn first_result(node: Node<'_>, source: &[u8]) -> Option<String> {
    let result = node.child_by_field_name(FIELD_RESULT)?;
    if result.kind() != PARAMETER_LIST {
        return first_return_identifier(result, source);
    }
    let param = children(result)
        .into_iter()
        .find(|param| param.kind() == PARAMETER_DECLARATION)?;
    first_return_identifier(param.child_by_field_name(FIELD_TYPE)?, source)
}

/// `_first_return_identifier`.
fn first_return_identifier(type_node: Node<'_>, source: &[u8]) -> Option<String> {
    let mut node = type_node;
    loop {
        match node.kind() {
            QUALIFIED_TYPE => return Some(text(node, source)),
            POINTER_TYPE => node = *named_children(node).first()?,
            _ => return return_type_identifier(node, source),
        }
    }
}

/// `_return_type_identifier`: a type identifier, a pointer to one or a
/// generic one's base, a qualified type as `pkg.T`; a container names
/// nothing.
fn return_type_identifier(type_node: Node<'_>, source: &[u8]) -> Option<String> {
    // The children still to try, innermost last: a pointer or a generic
    // type is tried child by child, depth first.
    let mut stack = vec![type_node];
    while let Some(node) = stack.pop() {
        let kind = node.kind();
        if CONTAINER_TYPES.contains(&kind) {
            continue;
        }
        if kind == TYPE_IDENTIFIER && !node.byte_range().is_empty() {
            return Some(text(node, source));
        }
        if kind == QUALIFIED_TYPE {
            if let Some(name) = qualified_type_text(node, source) {
                return Some(name);
            }
            continue;
        }
        if kind == POINTER_TYPE || kind == GENERIC_TYPE {
            stack.extend(children(node).into_iter().rev());
        }
    }
    None
}

/// `pkg.T` from a qualified type's fields (`_qualified_type_text`).
fn qualified_type_text(node: Node<'_>, source: &[u8]) -> Option<String> {
    let package = node.child_by_field_name(FIELD_PACKAGE)?;
    let name = node.child_by_field_name(FIELD_NAME)?;
    Some(format!(
        "{}{DOT_KEY}{}",
        text(package, source),
        text(name, source)
    ))
}

/// A method's signature (`go_ifaces.signature`): its parameters as the
/// graph stores them, one per declared name, a variadic one's type behind
/// `...`; and its results, one per name, `()` none.
pub fn signature(node: Node<'_>, source: &[u8]) -> Signature {
    let mut params = Vec::new();
    if let Some(list) = node.child_by_field_name(FIELD_PARAMETERS) {
        for declaration in named_children(list) {
            let variadic = declaration.kind() == VARIADIC_PARAMETER_DECLARATION;
            if declaration.kind() != PARAMETER_DECLARATION && !variadic {
                continue;
            }
            let mut type_text = stripped(declaration.child_by_field_name(FIELD_TYPE), source);
            if variadic {
                type_text = format!("{ELLIPSIS}{type_text}");
            }
            params.extend(std::iter::repeat_n(type_text, declared_names(declaration)));
        }
    }
    let mut results = Vec::new();
    match node.child_by_field_name(FIELD_RESULT) {
        None => {}
        Some(result) if result.kind() != PARAMETER_LIST => {
            results.push(stripped(Some(result), source));
        }
        Some(result) => {
            for declaration in named_children(result) {
                if declaration.kind() != PARAMETER_DECLARATION
                    && declaration.kind() != VARIADIC_PARAMETER_DECLARATION
                {
                    continue;
                }
                let type_text = stripped(declaration.child_by_field_name(FIELD_TYPE), source);
                results.extend(std::iter::repeat_n(type_text, declared_names(declaration)));
            }
        }
    }
    Signature { params, results }
}

/// How many parameters a declaration declares: one per name, and one for
/// a type alone.
fn declared_names(declaration: Node<'_>) -> usize {
    children(declaration)
        .into_iter()
        .filter(|child| child.kind() == IDENTIFIER)
        .count()
        .max(1)
}
