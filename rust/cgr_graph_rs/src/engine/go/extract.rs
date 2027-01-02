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
//!
//! Read with the tree walks' rules (`extract_with`), the summary also holds
//! the properties pass 2 writes on each definition's node and the file's
//! documentation (`props`), while the tree is still at hand; and what pass 2
//! holds of each for after stage 6, its type facts and each import's site,
//! with the parameters and fields the capture groups ask for (`facts`,
//! `extract_members`).

use std::collections::BTreeSet;

use tree_sitter::Node;

use super::builds::Expr;
use super::facts::{self, Groups, Members};
use super::props::{self, DefinitionProps, Enclosing, FileProps, Properties};
use super::syntax::{
    ARRAY_TYPE, ASSIGNMENT_STATEMENT, CALL_EXPRESSION, CHANNEL_TYPE, DOT, FIELD_BODY,
    FIELD_DECLARATION, FIELD_DECLARATION_LIST, FIELD_FUNCTION, FIELD_IDENTIFIER, FIELD_LEFT,
    FIELD_NAME, FIELD_PACKAGE, FIELD_PARAMETERS, FIELD_RECEIVER, FIELD_RESULT, FIELD_TYPE,
    FIELD_TYPE_ARGUMENTS, FIELD_TYPE_PARAMETERS, FIELD_VALUE, FUNCTION_DECLARATION, FUNCTION_TYPE,
    FUNC_LITERAL, GENERIC_TYPE, IDENTIFIER, IMPORT_DECLARATION, IMPORT_SPEC, IMPORT_SPEC_LIST,
    INTERFACE_TYPE, INTERPRETED_STRING_LITERAL, MAP_TYPE, METHOD_DECLARATION, METHOD_ELEM,
    PACKAGE_CLAUSE, PACKAGE_IDENTIFIER, PARAMETER_DECLARATION, PARAMETER_LIST,
    PARENTHESIZED_EXPRESSION, POINTER_TYPE, QUALIFIED_TYPE, SELECTOR_EXPRESSION, SLICE_TYPE,
    SOURCE_FILE, STRUCT_TYPE, TYPE_ALIAS, TYPE_ELEM, TYPE_IDENTIFIER, TYPE_PARAMETER_DECLARATION,
    TYPE_SPEC, VARIADIC_PARAMETER_DECLARATION, VAR_DECLARATION, VAR_SPEC,
};
use crate::engine::cut_names::CutNames;
use crate::engine::ignore::python_str::strip;
use crate::engine::merge::{Definition, Label, Parents, TypeLocation};
use crate::trees::Rules;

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
pub(crate) const ANONYMOUS: &str = "anonymous_";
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
    /// Where its name token starts, which the type checker names it by
    /// (`_register_go_name_alias`).
    pub name_position: Option<(usize, usize)>,
    /// Its single result's type name, for chained calls
    /// (`extract_return_type_name`).
    pub chain_return: Option<String>,
    /// Position of a result declared as one of the receiver's type parameters.
    pub result_parameter: Option<usize>,
    /// The parameters its body calls, with their places
    /// (`callable_parameter_indices`).
    pub callable_params: Vec<(String, usize)>,
    /// Its node's properties (`ingest_method`), when the file was read for
    /// them and it has a name.
    pub props: Option<Properties>,
}

/// Where a node is, as an edge's site records it (`node_site_properties`):
/// its start line from 1 and byte column from 0, then its end's.
pub type Site = (usize, usize, usize, usize);

/// An import as written: its local name, its path, and its spec's site,
/// which its IMPORTS edge carries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WrittenImport {
    pub local: String,
    pub path: String,
    pub site: Site,
    /// Whether `local` is only the path's last part: neither an alias nor a
    /// dot import's key.
    pub assumed: bool,
}

/// Go's own facts of a file, which its summary carries beside the
/// definitions: the package clause, each method spec's signature and each
/// free function's first result (by the definition's place in the file's
/// list), each interface's embedded types as written
/// (`go_ifaces.embedded_types`), the receiver methods stage 6 places, and
/// the file's build constraint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GoFile {
    /// What the file says about package variables (`package_bindings`).
    pub package_bindings: Vec<(String, Option<String>)>,
    pub package: Option<String>,
    pub signatures: Vec<(usize, Signature)>,
    pub first_results: Vec<(usize, String)>,
    pub interfaces: Vec<(usize, Vec<String>)>,
    pub receivers: Vec<Receiver>,
    pub constraint: Expr,
    /// The names of functions, types and methods an invalid byte cut short
    /// (`cut_names`), which the run warns of.
    pub cut_names: Vec<String>,
    /// Each free function's name token, by the definition's place.
    pub name_positions: Vec<(usize, (usize, usize))>,
    /// Each interface method spec's name token, with its place and its
    /// interface's (`_register_interface_method_location`).
    pub interface_method_names: Vec<(usize, usize, (usize, usize))>,
    /// Each free function's single result's type name, for chained calls
    /// (`extract_return_type_name`).
    pub chain_returns: Vec<(usize, String)>,
    /// Each struct's named fields and their types (`build_field_type_map`).
    pub fields: Vec<(usize, Vec<(String, String)>)>,
    pub struct_embeds: Vec<(usize, Vec<String>)>,
    /// Each alias's type as written (`type_aliases`).
    pub aliases: Vec<(usize, String)>,
    /// Each free function's parameters its body calls, with their places
    /// (`callable_parameter_indices`).
    pub callable_params: Vec<(usize, Vec<(String, usize)>)>,
    /// The file's documentation and each definition's node properties,
    /// when the file was read for them (`extract_with`).
    pub props: Option<FileProps>,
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
    extract_with(root, source, constraint, None)
}

/// `extract`, and with the tree walks' `rules` the properties pass 2 writes
/// on each definition's node and the module's documentation too.
pub fn extract_with(
    root: Node<'_>,
    source: &[u8],
    constraint: Expr,
    rules: Option<&Rules>,
) -> Extracted {
    extract_members(root, source, constraint, rules, Groups::default())
}

/// `extract_with`, and with the rules each definition's parameters and
/// fields too, where `groups` asks for them.
pub fn extract_members(
    root: Node<'_>,
    source: &[u8],
    constraint: Expr,
    rules: Option<&Rules>,
    groups: Groups,
) -> Extracted {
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
            package_bindings: package_bindings(root, &found.assignments, source),
            package: package_clause(root, source),
            signatures: Vec::new(),
            first_results: Vec::new(),
            interfaces: Vec::new(),
            receivers: Vec::new(),
            constraint,
            cut_names: found.cut_names(root, source),
            name_positions: Vec::new(),
            interface_method_names: Vec::new(),
            chain_returns: Vec::new(),
            fields: Vec::new(),
            struct_embeds: Vec::new(),
            aliases: Vec::new(),
            callable_params: Vec::new(),
            props: rules.map(|_| FileProps {
                constants: groups
                    .constant_limit
                    .map(|limit| super::facts::declared_constants(root, source, limit))
                    .unwrap_or_default(),
                docstring: super::docs::module_docstring(root, source),
                ..FileProps::default()
            }),
        },
    };
    let has_types = !found.types.is_empty();
    let reader = rules.map(|rules| props::Reader::with_groups(rules, groups));
    for function in &found.functions {
        extracted.function(*function, source, has_types, reader.as_ref());
    }
    for type_node in &found.types {
        extracted.type_declaration(*type_node, source, reader.as_ref());
    }
    extracted
}

/// What each name the file declares with a package-level `var` starts as: the
/// function or `pkg.Name` its initializer names, None for any other value.
/// With them, each bare name the file assigns to anywhere: a package variable
/// of that name may hold something else by the time it is called. A local of
/// the same name counts too, which costs an edge at most.
fn package_bindings(
    root: Node<'_>,
    assignments: &[Node<'_>],
    source: &[u8],
) -> Vec<(String, Option<String>)> {
    let mut bindings = Vec::new();
    let mut stack: Vec<Node<'_>> = children(root)
        .into_iter()
        .filter(|node| node.kind() == VAR_DECLARATION)
        .collect();
    while let Some(node) = stack.pop() {
        if node.kind() != VAR_SPEC {
            stack.extend(children(node));
            continue;
        }
        let values = node.child_by_field_name(FIELD_VALUE).map(children);
        let mut cursor = node.walk();
        let names = node.children_by_field_name(FIELD_NAME, &mut cursor);
        for (at, name) in names.enumerate() {
            let value = values
                .as_ref()
                .and_then(|values| values.get(at))
                .filter(|value| matches!(value.kind(), IDENTIFIER | SELECTOR_EXPRESSION))
                .map(|value| text(*value, source));
            bindings.push((text(name, source), value));
        }
    }
    let written: BTreeSet<&[u8]> = assignments
        .iter()
        .filter_map(|node| node.child_by_field_name(FIELD_LEFT))
        .flat_map(children)
        .filter(|name| name.kind() == IDENTIFIER)
        .map(|name| &source[name.byte_range()])
        .collect();
    bindings.extend(
        written
            .into_iter()
            .map(|name| (String::from_utf8_lossy(name).into_owned(), None)),
    );
    bindings
}

/// The nodes a file's query captures, each kind sorted by start and end
/// byte (`sorted_captures`).
struct Found<'t> {
    functions: Vec<Node<'t>>,
    types: Vec<Node<'t>>,
    imports: Vec<Node<'t>>,
    assignments: Vec<Node<'t>>,
}

impl<'t> Found<'t> {
    fn walk(root: Node<'t>) -> Found<'t> {
        let mut found = Found {
            functions: Vec::new(),
            types: Vec::new(),
            imports: Vec::new(),
            assignments: Vec::new(),
        };
        let mut stack = vec![root];
        while let Some(node) = stack.pop() {
            match node.kind() {
                FUNCTION_DECLARATION | METHOD_DECLARATION => found.functions.push(node),
                TYPE_SPEC | TYPE_ALIAS => found.types.push(node),
                IMPORT_DECLARATION => found.imports.push(node),
                ASSIGNMENT_STATEMENT => found.assignments.push(node),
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

impl Found<'_> {
    /// The names of the file's declarations, and of the methods of its
    /// interfaces, that an invalid byte cut short.
    fn cut_names(&self, root: Node<'_>, source: &[u8]) -> Vec<String> {
        let Some(cuts) = CutNames::of(root, source) else {
            return Vec::new();
        };
        let types = self.types.iter().flat_map(|node| {
            let interface = node
                .child_by_field_name(FIELD_TYPE)
                .filter(|node| node.kind() == INTERFACE_TYPE);
            let methods = interface.map(named_children).into_iter().flatten();
            std::iter::once(*node).chain(methods.filter(|node| node.kind() == METHOD_ELEM))
        });
        self.functions
            .iter()
            .copied()
            .chain(types)
            .filter_map(|node| node.child_by_field_name(FIELD_NAME))
            .map(|name| (text(name, source), name))
            .filter(|(written, name)| cuts.cut(written, Some(*name)))
            .map(|(written, _)| written)
            .collect()
    }
}

impl Extracted {
    /// A function or method declaration, as `_ingest_all_functions` takes
    /// it: a method with a receiver type waits; the rest register as
    /// functions, with their first result.
    fn function<'t>(
        &mut self,
        node: Node<'t>,
        source: &[u8],
        has_types: bool,
        rules: Option<&props::Reader<'_, 't>>,
    ) {
        if has_types && inside_a_type(node) {
            return;
        }
        let (line, column) = start(node);
        if node.kind() == METHOD_DECLARATION && node.child_by_field_name(FIELD_RECEIVER).is_some() {
            if let Some(receiver_type) = receiver_type_name(node, source) {
                let name = node
                    .child_by_field_name(FIELD_NAME)
                    .map(|name| text(name, source));
                let props = rules
                    .zip(name.as_deref())
                    .map(|(rules, name)| props::method(node, name, source, rules));
                if let (Some(rules), Some(read), true) =
                    (rules, self.go.props.as_mut(), props.is_some())
                {
                    let members = callable_members(node, source, rules);
                    if !members.is_empty() {
                        read.receivers.push((self.go.receivers.len(), members));
                    }
                }
                self.go.receivers.push(Receiver {
                    name,
                    receiver_type,
                    line,
                    column,
                    signature: signature(node, source),
                    name_position: node.child_by_field_name(FIELD_NAME).map(start),
                    chain_return: chain_return(node, source),
                    result_parameter: result_parameter(node, source),
                    callable_params: callable_params(node, source),
                    props,
                });
                return;
            }
        }
        let (scope, name) = function_name(node, source);
        let index = self.definitions.len();
        if let (Some(rules), Some(read)) = (rules, self.go.props.as_mut()) {
            read.definitions
                .push((index, props::function(node, &name, source, rules)));
            read.enclosed
                .extend(enclosing(node, source).map(|found| (index, found)));
            read.add_members(index, callable_members(node, source, rules));
        }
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
        if let Some(chain) = chain_return(node, source) {
            self.go.chain_returns.push((index, chain));
        }
        if let Some(name) = node.child_by_field_name(FIELD_NAME) {
            self.go.name_positions.push((index, start(name)));
        }
        let invoked = callable_params(node, source);
        if !invoked.is_empty() {
            self.go.callable_params.push((index, invoked));
        }
    }

    /// A `type_spec` or `type_alias`, as `_process_class_node` takes it,
    /// with its interface's method specs after it.
    fn type_declaration<'t>(
        &mut self,
        node: Node<'t>,
        source: &[u8],
        rules: Option<&props::Reader<'_, 't>>,
    ) {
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
        let name = text(name, source);
        let interface = underlying.filter(|node| node.kind() == INTERFACE_TYPE);
        let embeds = interface.map(|interface| embedded_types(interface, source));
        if let (Some(rules), Some(read)) = (rules, self.go.props.as_mut()) {
            let read_props =
                props::type_declaration(node, &name, label, embeds.as_deref(), source, rules);
            read.definitions.push((index, read_props));
            read.enclosed
                .extend(enclosing(node, source).map(|found| (index, found)));
            if rules.groups.fields {
                let fields = facts::declared_fields(node, source, &rules.siblings);
                read.add_members(
                    index,
                    Members {
                        fields,
                        ..Members::default()
                    },
                );
            }
        }
        self.definitions.push(Definition {
            name,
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
            append: false,
        });
        if node.kind() == TYPE_ALIAS {
            let aliased = underlying.and_then(|written| return_type_identifier(written, source));
            self.go.aliases.extend(aliased.map(|name| (index, name)));
        }
        if label == Label::Class {
            let StructFields { fields, embeds } = field_types(node, source);
            if !embeds.is_empty() {
                self.go.struct_embeds.push((index, embeds));
            }
            if !fields.is_empty() {
                self.go.fields.push((index, fields));
            }
        }
        // A type_spec starts at its name token, the position the type
        // checker's facts name the type by (`_record_type_location`).
        self.type_locations.push(TypeLocation {
            definition: index,
            line,
            column,
        });
        let (Some(interface), Some(embeds)) = (interface, embeds) else {
            return;
        };
        self.go.interfaces.push((index, embeds));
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
            self.go.interface_method_names.push((
                self.definitions.len(),
                index,
                start(method_name),
            ));
            let method_name = text(method_name, source);
            if let (Some(rules), Some(read)) = (rules, self.go.props.as_mut()) {
                let properties = props::method(method, &method_name, source, rules);
                read.definitions.push((
                    self.definitions.len(),
                    DefinitionProps {
                        label: Label::Method,
                        properties,
                    },
                ));
                read.add_members(
                    self.definitions.len(),
                    callable_members(method, source, rules),
                );
            }
            self.definitions.push(Definition {
                name: method_name,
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

/// What a function or method holds beyond its node: its type facts, and
/// its parameters when their group is on.
fn callable_members<'t>(node: Node<'t>, source: &[u8], rules: &props::Reader<'_, 't>) -> Members {
    Members {
        facts: facts::type_facts(node, source, &rules.lists),
        parameters: if rules.groups.parameters {
            facts::declared_parameters(node, source)
        } else {
            Vec::new()
        },
        fields: Vec::new(),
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
pub(crate) fn start(node: Node<'_>) -> (usize, usize) {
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

pub(crate) fn children(node: Node<'_>) -> Vec<Node<'_>> {
    let mut cursor = node.walk();
    node.children(&mut cursor).collect()
}

pub(crate) fn named_children(node: Node<'_>) -> Vec<Node<'_>> {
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
    let alias = alias.filter(|alias| !alias.is_empty());
    let assumed = alias.is_none() && !dot;
    let package = match alias {
        Some(alias) => alias,
        None => path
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
    let (begin, end) = (spec.start_position(), spec.end_position());
    Some(WrittenImport {
        local,
        path,
        site: (begin.row + 1, begin.column, end.row + 1, end.column),
        assumed,
    })
}

/// Between a qualified type's package and name, and before the key a dot
/// import binds its package under, a name no identifier can be.
const DOT_KEY: char = '.';
/// Between the line and column an anonymous function's name spells.
pub(crate) const POSITION_SEPARATOR: char = '_';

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

/// The declaration `node` is declared in, as `_determine_function_parent`
/// climbs from it: the first function or method above it short of the
/// file, named as `_enclosing_function_parent` names it. None for one at
/// the file's level, which its module contains.
fn enclosing(node: Node<'_>, source: &[u8]) -> Option<Enclosing> {
    let mut current = node.parent();
    while let Some(ancestor) = current.filter(|ancestor| ancestor.kind() != SOURCE_FILE) {
        if matches!(ancestor.kind(), FUNCTION_DECLARATION | METHOD_DECLARATION) {
            return Some(declared_in(ancestor, source));
        }
        current = ancestor.parent();
    }
    None
}

/// A function or method declaration as the definitions inside it name it:
/// a method with a name and a receiver type by its start, since it is
/// named under its type only at stage 6; any other by the name it asks
/// for.
fn declared_in(declaration: Node<'_>, source: &[u8]) -> Enclosing {
    let named = declaration
        .child_by_field_name(FIELD_NAME)
        .is_some_and(|name| !name.byte_range().is_empty());
    if declaration.kind() == METHOD_DECLARATION
        && declaration.child_by_field_name(FIELD_RECEIVER).is_some()
        && named
        && receiver_type_name(declaration, source).is_some()
    {
        let (line, column) = start(declaration);
        return Enclosing::Receiver(line, column);
    }
    let (scope, name) = function_name(declaration, source);
    Enclosing::Declaration { scope, name }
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
pub(crate) fn first_result(node: Node<'_>, source: &[u8]) -> Option<String> {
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

/// A struct's named fields and their types (`build_field_type_map`): the
/// type spec's struct child's field list, each named field typed by the
/// first type identifier in its type; a later field of the same name wins.
#[derive(Default)]
pub(crate) struct StructFields {
    pub fields: Vec<(String, String)>,
    pub embeds: Vec<String>,
}

impl StructFields {
    fn insert(&mut self, name: String, ty: &str) {
        match self.fields.iter_mut().find(|(held, _)| *held == name) {
            Some(held) => held.1 = ty.to_owned(),
            None => self.fields.push((name, ty.to_owned())),
        }
    }
}

pub(crate) fn field_types(node: Node<'_>, source: &[u8]) -> StructFields {
    let mut result = StructFields::default();
    let Some(structure) = children(node)
        .into_iter()
        .find(|child| child.kind() == STRUCT_TYPE)
    else {
        return result;
    };
    let Some(list) = children(structure)
        .into_iter()
        .find(|child| child.kind() == FIELD_DECLARATION_LIST)
    else {
        return result;
    };
    for declaration in children(list) {
        if declaration.kind() != FIELD_DECLARATION {
            continue;
        }
        // An anonymous field supplies both an explicit selector and a
        // promotion path. Keep the qualifier in the declaring file.
        if declaration.child_by_field_name(FIELD_NAME).is_none() {
            if let Some(written) = declaration
                .child_by_field_name(FIELD_TYPE)
                .and_then(|ty| return_type_identifier(ty, source))
            {
                let name = written.rsplit(DOT_KEY).next().unwrap_or(&written);
                result.insert(name.to_owned(), &written);
                result.embeds.push(written);
            }
            continue;
        }
        let Some(type_name) = declaration.child_by_field_name(FIELD_TYPE).and_then(|ty| {
            if ty.kind() == FUNCTION_TYPE {
                Some(text(ty, source))
            } else {
                type_identifier_text(ty, source)
            }
        }) else {
            continue;
        };
        for child in children(declaration) {
            if child.kind() != FIELD_IDENTIFIER || child.byte_range().is_empty() {
                continue;
            }
            result.insert(text(child, source), &type_name);
        }
    }
    result
}

/// `go_parameter_names`: the names of a function's parameter
/// declarations, a variadic one's left out.
pub fn parameter_names(node: Node<'_>, source: &[u8]) -> Vec<String> {
    let Some(params) = node.child_by_field_name(FIELD_PARAMETERS) else {
        return Vec::new();
    };
    let mut names = Vec::new();
    for declaration in named_children(params) {
        if declaration.kind() != PARAMETER_DECLARATION {
            continue;
        }
        for child in children(declaration) {
            if child.kind() == IDENTIFIER && !child.byte_range().is_empty() {
                names.push(text(child, source));
            }
        }
    }
    names
}

/// The bare calls of a function's parameters in its body, closures that do
/// not rebind them included (`_scan_invoked_parameters`), each name's in
/// the order the scan meets them.
pub fn parameter_invocations<'t>(node: Node<'t>, source: &[u8]) -> Vec<(String, Vec<Node<'t>>)> {
    let names = parameter_names(node, source);
    let mut sites: Vec<(String, Vec<Node<'t>>)> = Vec::new();
    let Some(body) = node.child_by_field_name(FIELD_BODY) else {
        return sites;
    };
    if names.is_empty() {
        return sites;
    }
    // (scope, candidates): a closure scans its own subtree with what it
    // does not rebind, at once, before the outer scan goes on.
    let mut scopes: Vec<(Node<'t>, Vec<String>)> = vec![(body, names)];
    while let Some((scope, candidates)) = scopes.pop() {
        if candidates.is_empty() {
            continue;
        }
        let mut stack = vec![scope];
        while let Some(current) = stack.pop() {
            for child in children(current) {
                if child.kind() == CALL_EXPRESSION {
                    if let Some(function) = child
                        .child_by_field_name(FIELD_FUNCTION)
                        .filter(|function| function.kind() == IDENTIFIER)
                    {
                        let name = text(function, source);
                        if candidates.contains(&name) {
                            match sites.iter_mut().find(|(held, _)| *held == name) {
                                Some((_, found)) => found.push(child),
                                None => sites.push((name, vec![child])),
                            }
                        }
                    }
                }
                if child.kind() == FUNC_LITERAL {
                    let bound = parameter_names(child, source);
                    let inner: Vec<String> = candidates
                        .iter()
                        .filter(|name| !bound.contains(name))
                        .cloned()
                        .collect();
                    invoked_in(child, &inner, source, &mut sites);
                } else {
                    stack.push(child);
                }
            }
        }
    }
    for (_, found) in &mut sites {
        found.sort_by_key(Node::start_byte);
    }
    sites
}

/// The scan of one closure, depth first as Python's recursion runs it.
fn invoked_in<'t>(
    scope: Node<'t>,
    candidates: &[String],
    source: &[u8],
    sites: &mut Vec<(String, Vec<Node<'t>>)>,
) {
    if candidates.is_empty() {
        return;
    }
    let mut stack = vec![scope];
    while let Some(current) = stack.pop() {
        for child in children(current) {
            if child.kind() == CALL_EXPRESSION {
                if let Some(function) = child
                    .child_by_field_name(FIELD_FUNCTION)
                    .filter(|function| function.kind() == IDENTIFIER)
                {
                    let name = text(function, source);
                    if candidates.contains(&name) {
                        match sites.iter_mut().find(|(held, _)| *held == name) {
                            Some((_, found)) => found.push(child),
                            None => sites.push((name, vec![child])),
                        }
                    }
                }
            }
            if child.kind() == FUNC_LITERAL {
                let bound = parameter_names(child, source);
                let inner: Vec<String> = candidates
                    .iter()
                    .filter(|name| !bound.contains(name))
                    .cloned()
                    .collect();
                invoked_in(child, &inner, source, sites);
            } else {
                stack.push(child);
            }
        }
    }
}

/// `callable_parameter_indices`: each parameter the body calls, by its
/// place among the parameter names.
pub fn callable_params(node: Node<'_>, source: &[u8]) -> Vec<(String, usize)> {
    let names = parameter_names(node, source);
    let invoked = parameter_invocations(node, source);
    let mut found: Vec<(String, usize)> = Vec::new();
    for (index, name) in names.iter().enumerate() {
        if !invoked.iter().any(|(held, _)| held == name) {
            continue;
        }
        match found.iter_mut().find(|(held, _)| held == name) {
            Some(entry) => entry.1 = index,
            None => found.push((name.clone(), index)),
        }
    }
    found
}

/// A declaration's single result's type name, for chained calls
/// (`extract_return_type_name`): none for a result list, a container, or a
/// type parameter the call's type argument stands for.
pub fn chain_return(node: Node<'_>, source: &[u8]) -> Option<String> {
    let result = node.child_by_field_name(FIELD_RESULT)?;
    if result.kind() == PARAMETER_LIST {
        return None;
    }
    let name = return_type_identifier(result, source)?;
    (!type_parameter_names(node, source).contains(&name)).then_some(name)
}

fn result_parameter(method: Node<'_>, source: &[u8]) -> Option<usize> {
    let result = method.child_by_field_name(FIELD_RESULT)?;
    if result.kind() != TYPE_IDENTIFIER {
        return None;
    }
    let name = text(result, source);
    type_parameter_names(method, source)
        .iter()
        .position(|arg| arg == &name)
}

/// The function's own type parameters, and the names a generic receiver
/// binds (`_type_parameter_names`).
fn type_parameter_names(node: Node<'_>, source: &[u8]) -> Vec<String> {
    let mut names = Vec::new();
    if let Some(params) = node.child_by_field_name(FIELD_TYPE_PARAMETERS) {
        for declaration in named_children(params) {
            if declaration.kind() != TYPE_PARAMETER_DECLARATION {
                continue;
            }
            let mut cursor = declaration.walk();
            names.extend(
                declaration
                    .children_by_field_name(FIELD_NAME, &mut cursor)
                    .map(|name| text(name, source))
                    .filter(|name| !name.is_empty()),
            );
        }
    }
    if let Some(receiver) = node.child_by_field_name(FIELD_RECEIVER) {
        for param in named_children(receiver) {
            if param.kind() != PARAMETER_DECLARATION {
                continue;
            }
            let mut type_node = param.child_by_field_name(FIELD_TYPE);
            if let Some(pointer) = type_node.filter(|node| node.kind() == POINTER_TYPE) {
                type_node = named_children(pointer).first().copied();
            }
            let Some(generic) = type_node.filter(|node| node.kind() == GENERIC_TYPE) else {
                continue;
            };
            let Some(arguments) = generic.child_by_field_name(FIELD_TYPE_ARGUMENTS) else {
                continue;
            };
            for element in named_children(arguments) {
                if element.kind() != TYPE_ELEM {
                    continue;
                }
                names.extend(
                    named_children(element)
                        .into_iter()
                        .filter(|ident| ident.kind() == TYPE_IDENTIFIER)
                        .map(|ident| text(ident, source))
                        .filter(|name| !name.is_empty()),
                );
            }
        }
    }
    names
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
