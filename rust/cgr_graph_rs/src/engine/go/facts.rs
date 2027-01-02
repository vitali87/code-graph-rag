//! What pass 2 holds of each Go definition for after stage 6, and the
//! parameters and fields it declares, computed where the engine reads the
//! file (docs/reports/PHASE3_GO.md, section 3, stage 4), for the run to take
//! in place of what Python's pass 2 and stage 6 queue and write. Each is a
//! port of the Python that reads it, rule for rule:
//!
//! - a function's or method's type facts (`_extract_go_type_facts` in
//!   `codebase_rag/parsers/type_facts.py`, as `queue_type_facts` holds them):
//!   its result as written and one type per declared parameter, each with the
//!   span of its annotation, whose names `_mask_annotation_ast` blanks where
//!   they declare something rather than name a type, so the shared pass that
//!   turns them into RETURNS and ACCEPTS edges finds the same names at the
//!   same places;
//! - its parameters (`go_declared_parameters` in
//!   `codebase_rag/parsers/parameter_nodes.py`): one slot per declared name,
//!   `_` and a type alone holding their place but no node;
//! - a struct's fields (`go_declared_fields` in
//!   `codebase_rag/parsers/field_nodes.py`): one per name, an embedded type
//!   named after its bare type, each with its declaration's doc comment.
//!
//! The rows and the pending facts are built from these once the fold has
//! named the definitions (`index`, `rows`).
//! `codebase_rag/tests/test_go_engine_definition_facts.py` holds every one
//! to what Python queues and writes, on every Go snippet the tests write.

use std::cell::RefCell;
use std::collections::HashMap;
use std::ops::Range;

use tree_sitter::Node;

use super::docs::{self, SiblingIndex};
use super::extract::{children, named_children, start, text, Site};
use super::props::{NodeRow, Properties, Value, DOCSTRING, MODIFIERS, NAME, START_COL, START_LINE};
use super::syntax::{
    FIELD_DECLARATION, FIELD_DECLARATION_LIST, FIELD_IDENTIFIER, FIELD_NAME, FIELD_PARAMETERS,
    FIELD_RESULT, FIELD_TYPE, FIELD_TYPE_PARAMETERS, IDENTIFIER, PARAMETER_DECLARATION,
    QUALIFIED_TYPE, STRUCT_TYPE, TYPE_IDENTIFIER, TYPE_PARAMETER_DECLARATION, TYPE_PARAMETER_LIST,
    VARIADIC_PARAMETER_DECLARATION,
};
use crate::engine::ignore::python_str::strip;
use crate::engine::merge::Label;

#[cfg(test)]
mod tests;

/// `cs.NodeLabel.PARAMETER` and `FIELD`.
pub const PARAMETER: &str = "Parameter";
pub const FIELD: &str = "Field";
/// `cs.RelationshipType.HAS_PARAMETER` and `HAS_FIELD`.
pub const HAS_PARAMETER: &str = "HAS_PARAMETER";
pub const HAS_FIELD: &str = "HAS_FIELD";

// The members' keys, each `codebase_rag/constants`' `KEY_*` of its name
// (`NAMES`).
pub const INDEX: &str = "index";
pub const IS_VARIADIC: &str = "is_variadic";
pub const HAS_DEFAULT: &str = "has_default";
pub const TYPE_NAME: &str = "type_name";
pub const IS_STATIC: &str = "is_static";

/// Before a variadic parameter's type (`cs.LANG_ELLIPSIS`).
const ELLIPSIS: &str = "...";
/// A blank parameter name, which binds nothing (`cs.CHAR_UNDERSCORE`).
const BLANK: &str = "_";
/// Between an embedded field's package and its type, and between a
/// member's owner and its name or place (`cs.SEPARATOR_DOT`).
const DOT: &str = ".";
/// What a wildcard import's key starts with (`cs.IMPORTED_NAME_WILDCARD`).
const WILDCARD: &str = "*";
/// What a blanked byte becomes, and the one byte blanking keeps, so every
/// offset into a masked annotation is the source's.
const BLANK_BYTE: u8 = b' ';
const LINE_FEED: u8 = b'\n';

/// The graph's names the members carry, each as `(name in
/// codebase_rag/constants, value)`, which the Python suite holds to the
/// constants.
pub const NAMES: &[(&str, &str)] = &[
    ("PARAMETER", PARAMETER),
    ("FIELD", FIELD),
    ("HAS_PARAMETER", HAS_PARAMETER),
    ("HAS_FIELD", HAS_FIELD),
    ("KEY_INDEX", INDEX),
    ("KEY_IS_VARIADIC", IS_VARIADIC),
    ("KEY_HAS_DEFAULT", HAS_DEFAULT),
    ("KEY_TYPE_NAME", TYPE_NAME),
    ("KEY_IS_STATIC", IS_STATIC),
    ("LANG_ELLIPSIS", ELLIPSIS),
    ("CHAR_UNDERSCORE", BLANK),
    ("SEPARATOR_DOT", DOT),
    ("IMPORTED_NAME_WILDCARD", WILDCARD),
];

/// The node kinds `_mask_annotation_ast` blanks or reads that no Go tree
/// holds: the other languages' (a TypeScript property's name, a Rust
/// lifetime, Python's strings, the parameter and type-parameter forms of
/// TypeScript and Rust). A test asks the compiled grammar for each, so the
/// port's reading of Go's three (`field_identifier`, a parameter
/// declaration's names, a type parameter list's) stays the whole of it.
pub const OTHER_LANGUAGES_KINDS: &[&str] = &[
    "property_identifier",
    "shorthand_property_identifier",
    "lifetime",
    "string_fragment",
    "string",
    "string_content",
    "infer_type",
    "required_parameter",
    "optional_parameter",
    "rest_parameter",
    "index_signature",
    "parameter",
    "type_binding",
    "tuple_element",
    "type_parameter",
    "mapped_type_clause",
    "conditional_type",
    "constructor_type",
    "construct_signature",
    "call_signature",
    "method_signature",
    "constrained_type",
    "default_type",
];

/// What the shared pass reads an annotation from (`AnnotationSpan`): its
/// text with the names that declare something blanked, and where it starts,
/// its row from 0 and its byte column.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Span {
    pub text: String,
    pub row: usize,
    pub column: usize,
}

/// A function's or method's annotations (`TypeFacts`): its result as
/// written, when it has one; one type per declared parameter, when it has a
/// parameter list; and the span of each.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TypeFacts {
    pub return_type: Option<String>,
    pub param_types: Option<Vec<String>>,
    pub return_span: Option<Span>,
    pub param_spans: Option<Vec<Option<Span>>>,
}

impl TypeFacts {
    /// The facts where `queue_type_facts` queues them: with a result or a
    /// parameter's type.
    pub fn queued(self) -> Option<Self> {
        let queued = self.return_type.is_some()
            || self
                .param_types
                .as_ref()
                .is_some_and(|types| !types.is_empty());
        queued.then_some(self)
    }
}

/// One parameter as the source declares it (`DeclaredParameter`): Go has no
/// default values, so none carries one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeclaredParameter {
    pub name: String,
    pub index: usize,
    pub line: usize,
    pub column: usize,
    pub type_name: Option<String>,
    pub variadic: bool,
}

/// One field as a struct declares it (`DeclaredField`): Go marks neither
/// modifiers nor a static field, so it carries none.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeclaredField {
    pub name: String,
    pub line: usize,
    pub column: usize,
    pub type_name: Option<String>,
    pub docstring: Option<String>,
}

/// A module-level constant as written. A spec without an expression list
/// inherits the previous type, but has no written value of its own.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeclaredConstant {
    pub name: String,
    pub line: usize,
    pub column: usize,
    pub type_name: Option<String>,
    pub value: Option<String>,
    pub docstring: Option<String>,
}

pub fn declared_constants(root: Node<'_>, source: &[u8], limit: usize) -> Vec<DeclaredConstant> {
    use super::syntax::{COMMENT, CONST_DECLARATION, CONST_SPEC, FIELD_VALUE};
    let siblings = SiblingIndex::default();
    let mut out = Vec::new();
    for group in named_children(root)
        .into_iter()
        .filter(|c| c.kind() == CONST_DECLARATION)
    {
        let shared = docs::definition_docstring(group, source, &siblings);
        let mut type_name = None;
        for spec in named_children(group)
            .into_iter()
            .filter(|c| c.kind() == CONST_SPEC)
        {
            let docstring = match (&shared, docs::definition_docstring(spec, source, &siblings)) {
                (Some(group), Some(local)) => Some(format!("{group}\n\n{local}")),
                (_, local) => local.or_else(|| shared.clone()),
            };
            let mut values = Vec::new();
            if let Some(expressions) = spec.child_by_field_name(FIELD_VALUE) {
                type_name = spec
                    .child_by_field_name(FIELD_TYPE)
                    .map(|ty| text(ty, source))
                    .filter(|s| !s.is_empty());
                values = named_children(expressions)
                    .into_iter()
                    .filter(|c| c.kind() != COMMENT)
                    .collect();
            }
            let mut cursor = spec.walk();
            let names: Vec<_> = spec
                .children_by_field_name(FIELD_NAME, &mut cursor)
                .filter(|n| n.kind() == IDENTIFIER)
                .collect();
            for (i, name) in names.iter().copied().enumerate() {
                let (line, column) = start(name);
                let name = text(name, source);
                if name.is_empty() || name == BLANK {
                    continue;
                }
                let value = (names.len() == values.len())
                    .then(|| strip(&text(values[i], source)).to_owned())
                    .filter(|s| !s.is_empty() && s.chars().count() <= limit);
                out.push(DeclaredConstant {
                    name,
                    line,
                    column,
                    type_name: type_name.clone(),
                    value,
                    docstring: docstring.clone(),
                });
            }
        }
    }
    out
}

/// What one definition contributes beyond its own node: its type facts,
/// when pass 2 queues any (`queue_type_facts`), and its parameters and
/// fields, when their groups are on.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Members {
    pub facts: Option<TypeFacts>,
    pub parameters: Vec<DeclaredParameter>,
    pub fields: Vec<DeclaredField>,
}

impl Members {
    pub fn is_empty(&self) -> bool {
        self.facts.is_none() && self.parameters.is_empty() && self.fields.is_empty()
    }
}

/// The capture groups that ask pass 2 for members: `parameters` writes each
/// callable's Parameter nodes, `fields` each struct's Field nodes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Groups {
    pub parameters: bool,
    pub fields: bool,
    /// Maximum value length in characters, only when constants were requested.
    pub constant_limit: Option<usize>,
}

/// What reading one file's annotations keeps across them: the type
/// parameter list each ancestor holds outside its field, which
/// `_enclosing_type_params` looks for among a node's children, the file's
/// own among them, once per ancestor rather than once per annotation.
#[derive(Default)]
pub struct Lists<'t> {
    found: RefCell<HashMap<usize, Option<Node<'t>>>>,
}

impl<'t> Lists<'t> {
    /// `cur.child_by_field_name("type_parameters")`, else its first named
    /// child that is a type parameter list.
    fn of(&self, node: Node<'t>) -> Option<Node<'t>> {
        if let Some(list) = node.child_by_field_name(FIELD_TYPE_PARAMETERS) {
            return Some(list);
        }
        *self.found.borrow_mut().entry(node.id()).or_insert_with(|| {
            named_children(node)
                .into_iter()
                .find(|child| child.kind() == TYPE_PARAMETER_LIST)
        })
    }
}

/// `_text`: a node's text stripped, or "" for none.
fn stripped(node: Option<Node<'_>>, source: &[u8]) -> String {
    node.map(|node| strip(&text(node, source)).to_owned())
        .unwrap_or_default()
}

/// `extract_type_facts(node, GO)`, or None where `queue_type_facts` queues
/// nothing: no result and no parameter types.
pub fn type_facts<'t>(node: Node<'t>, source: &[u8], lists: &Lists<'t>) -> Option<TypeFacts> {
    let result = node.child_by_field_name(FIELD_RESULT);
    let return_type = Some(stripped(result, source)).filter(|written| !written.is_empty());
    let return_span = return_type
        .as_ref()
        .and(result)
        .and_then(|result| span(result, source, lists));
    let mut facts = TypeFacts {
        return_type,
        param_types: None,
        return_span,
        param_spans: None,
    };
    if let Some(params) = node.child_by_field_name(FIELD_PARAMETERS) {
        let mut types = Vec::new();
        let mut spans = Vec::new();
        for declaration in named_children(params) {
            let variadic = declaration.kind() == VARIADIC_PARAMETER_DECLARATION;
            if declaration.kind() != PARAMETER_DECLARATION && !variadic {
                continue;
            }
            let type_node = declaration.child_by_field_name(FIELD_TYPE);
            let mut type_text = stripped(type_node, source);
            if variadic {
                type_text = format!("{ELLIPSIS}{type_text}");
            }
            let type_span = type_node.and_then(|node| span(node, source, lists));
            // `a, b int` declares two parameters of one type; `int` alone one.
            let count = children(declaration)
                .into_iter()
                .filter(|child| child.kind() == IDENTIFIER)
                .count()
                .max(1);
            types.extend(std::iter::repeat_n(type_text, count));
            spans.extend(std::iter::repeat_n(type_span, count));
        }
        facts.param_types = Some(types);
        facts.param_spans = Some(spans);
    }
    facts.queued()
}

/// `_node_span`: an annotation with text, masked, and its start.
fn span<'t>(node: Node<'t>, source: &[u8], lists: &Lists<'t>) -> Option<Span> {
    if strip(&text(node, source)).is_empty() {
        return None;
    }
    let point = node.start_position();
    Some(Span {
        text: masked(node, source, lists),
        row: point.row,
        column: point.column,
    })
}

/// `_mask_annotation_ast` for a Go annotation: its bytes with a field's or
/// a method spec's name, a parameter declaration's names and each use of a
/// type parameter around it blanked in place, decoded as Python decodes
/// them. A Go grammar holds none of the kinds the other languages' masking
/// reads (`OTHER_LANGUAGES_KINDS`), and its function types declare no type
/// parameters, so the names shadowed are the same at every depth.
pub fn masked<'t>(node: Node<'t>, source: &[u8], lists: &Lists<'t>) -> String {
    let base = node.start_byte();
    let mut buf = source[node.byte_range()].to_vec();
    let shadowed = enclosing_type_params(node, source, lists);
    let mut stack = vec![node];
    while let Some(current) = stack.pop() {
        if current.kind() == FIELD_IDENTIFIER || is_shadowed(current, &shadowed, source) {
            blank(&mut buf, base, current);
            continue;
        }
        let mut declared = Vec::new();
        if current.kind() == PARAMETER_DECLARATION {
            let mut cursor = current.walk();
            for name in current.children_by_field_name(FIELD_NAME, &mut cursor) {
                blank(&mut buf, base, name);
                declared.push(name);
            }
        }
        stack.extend(
            named_children(current)
                .into_iter()
                .filter(|child| !declared.contains(child)),
        );
    }
    String::from_utf8_lossy(&buf).into_owned()
}

/// `_blank_bytes`: each byte of `node` but a line feed made a space.
pub fn blank(buf: &mut [u8], base: usize, node: Node<'_>) {
    let end = node.end_byte().saturating_sub(base).min(buf.len());
    let begin = node.start_byte().saturating_sub(base).min(end);
    blank_range(buf, begin..end);
}

/// The same of a range of `buf`'s own (`_blank_byte_range`).
pub fn blank_range(buf: &mut [u8], range: Range<usize>) {
    for byte in &mut buf[range] {
        if *byte != LINE_FEED {
            *byte = BLANK_BYTE;
        }
    }
}

/// `_is_shadowed_type_ref`: a use of a type parameter in scope, not the
/// name part of a qualified type.
fn is_shadowed(node: Node<'_>, shadowed: &[String], source: &[u8]) -> bool {
    if shadowed.is_empty() || !matches!(node.kind(), TYPE_IDENTIFIER | IDENTIFIER) {
        return false;
    }
    if node
        .parent()
        .is_some_and(|parent| parent.kind() == QUALIFIED_TYPE)
    {
        return false;
    }
    let name = stripped(Some(node), source);
    shadowed.contains(&name)
}

/// `_enclosing_type_params`: the type parameters every declaration around
/// `node` declares.
fn enclosing_type_params<'t>(node: Node<'t>, source: &[u8], lists: &Lists<'t>) -> Vec<String> {
    let mut names = Vec::new();
    let mut current = node.parent();
    while let Some(ancestor) = current {
        if let Some(list) = lists.of(ancestor) {
            for param in named_children(list) {
                if param.kind() != TYPE_PARAMETER_DECLARATION {
                    continue;
                }
                let mut cursor = param.walk();
                names.extend(
                    param
                        .children_by_field_name(FIELD_NAME, &mut cursor)
                        .map(|name| stripped(Some(name), source))
                        .filter(|name| !name.is_empty()),
                );
            }
        }
        current = ancestor.parent();
    }
    names
}

/// `go_declared_parameters`: `a, b int` is two slots of one type, `opts
/// ...Opt` one variadic slot; a blank `_` and a type alone (`func f(int)`)
/// keep their place but declare no parameter. The receiver is not in the
/// parameter list.
pub fn declared_parameters(node: Node<'_>, source: &[u8]) -> Vec<DeclaredParameter> {
    let Some(params) = node.child_by_field_name(FIELD_PARAMETERS) else {
        return Vec::new();
    };
    let mut slots = Slots::default();
    for declaration in named_children(params) {
        // `_field_type_text`: as written, unstripped.
        let type_text = declaration
            .child_by_field_name(FIELD_TYPE)
            .map(|type_node| text(type_node, source));
        match declaration.kind() {
            PARAMETER_DECLARATION => {
                let names: Vec<Node<'_>> = children(declaration)
                    .into_iter()
                    .filter(|child| child.kind() == IDENTIFIER)
                    .collect();
                if names.is_empty() {
                    slots.index += 1;
                }
                for name in names {
                    slots.add(binding(name, source), type_text.clone(), false);
                }
            }
            VARIADIC_PARAMETER_DECLARATION => {
                let name = children(declaration)
                    .into_iter()
                    .find(|child| child.kind() == IDENTIFIER)
                    .and_then(|name| binding(name, source));
                let type_name = format!("{ELLIPSIS}{}", type_text.unwrap_or_default());
                slots.add(name, Some(type_name), true);
            }
            _ => {}
        }
    }
    slots.declared
}

/// `_go_binding`: a name's text and start, unless it is the blank `_`.
fn binding(name: Node<'_>, source: &[u8]) -> Option<(String, (usize, usize))> {
    let written = text(name, source);
    (written != BLANK).then(|| (written, start(name)))
}

/// `_Slots`: each slot's place, whether or not it declares a parameter.
#[derive(Default)]
struct Slots {
    declared: Vec<DeclaredParameter>,
    index: usize,
}

impl Slots {
    fn add(
        &mut self,
        name: Option<(String, (usize, usize))>,
        type_name: Option<String>,
        variadic: bool,
    ) {
        if let Some((name, (line, column))) = name.filter(|(name, _)| !name.is_empty()) {
            self.declared.push(DeclaredParameter {
                name,
                index: self.index,
                line,
                column,
                type_name: type_name.filter(|written| !written.is_empty()),
                variadic,
            });
        }
        self.index += 1;
    }
}

/// `go_declared_fields`: the fields of the struct a type declares directly,
/// one per name, each at its name; an embedded field, which promotes under
/// its type's name, named after the type less any package and placed at the
/// type. Each carries its declaration's doc comment.
pub fn declared_fields<'t>(
    type_node: Node<'t>,
    source: &[u8],
    siblings: &SiblingIndex<'t>,
) -> Vec<DeclaredField> {
    let mut fields = Vec::new();
    let Some(list) = children(type_node)
        .into_iter()
        .find(|child| child.kind() == STRUCT_TYPE)
        .and_then(|structure| {
            children(structure)
                .into_iter()
                .find(|child| child.kind() == FIELD_DECLARATION_LIST)
        })
    else {
        return fields;
    };
    for declaration in children(list) {
        if declaration.kind() != FIELD_DECLARATION {
            continue;
        }
        let type_field = declaration.child_by_field_name(FIELD_TYPE);
        let type_name = type_field
            .map(|type_node| text(type_node, source))
            .filter(|written| !written.is_empty());
        let mut cursor = declaration.walk();
        let names: Vec<Node<'t>> = declaration
            .children_by_field_name(FIELD_NAME, &mut cursor)
            .collect();
        // The grammar's `type` field leaves out an embedded pointer's `*`,
        // so only the package is taken off.
        let named: Vec<(String, (usize, usize))> = if names.is_empty() {
            type_field
                .zip(type_name.as_deref())
                .map(|(type_node, written)| {
                    let bare = written.rsplit(DOT).next().unwrap_or(written);
                    (bare.to_owned(), start(type_node))
                })
                .into_iter()
                .collect()
        } else {
            names
                .into_iter()
                .map(|name| (text(name, source), start(name)))
                .collect()
        };
        let named: Vec<_> = named
            .into_iter()
            .filter(|(name, _)| !name.is_empty())
            .collect();
        if named.is_empty() {
            continue;
        }
        let docstring = docs::definition_docstring(declaration, source, siblings);
        fields.extend(
            named
                .into_iter()
                .map(|(name, (line, column))| DeclaredField {
                    name,
                    line,
                    column,
                    type_name: type_name.clone(),
                    docstring: docstring.clone(),
                }),
        );
    }
    fields
}

/// A type fact as pass 2 queues it (`PendingTypeFact`): the function or
/// method it annotates, by its label and the name the fold gave it, the
/// module and the file (from the root) that declare it, and its facts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingFacts {
    pub label: Label,
    pub qualified_name: String,
    pub module_qn: String,
    pub path: String,
    pub facts: TypeFacts,
}

/// A parameter's or a field's declared type as pass 2 queues it for the
/// OF_TYPE pass (`PendingParameterType`, `PendingFieldType`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingType {
    pub qualified_name: String,
    pub module_qn: String,
    pub type_name: String,
    pub path: String,
}

/// An import as `_defer_module_import_edges` queues its IMPORTS edge
/// (`DeferredImportEdge`): the importing module, the module the binding
/// maps to as pass 2 wrote it, and the site, with the binding's name as its
/// alias unless the binding names none (`_import_site_props`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingImport {
    pub module_qn: String,
    pub full_name: String,
    pub site: Site,
    pub alias: Option<String>,
}

/// What pass 2 or stage 6 holds of a Go file for after stage 6, each list
/// in the order Python queues it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Pending {
    pub type_facts: Vec<PendingFacts>,
    pub parameter_types: Vec<PendingType>,
    pub field_types: Vec<PendingType>,
    pub imports: Vec<PendingImport>,
}

/// A Parameter or Field row and what declares it: a parameter's edge
/// carries its place (`HAS_PARAMETER {index}`), a field's nothing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Member {
    pub owner_label: Label,
    pub owner_qn: String,
    pub index: Option<usize>,
    pub row: NodeRow,
}

/// A file's IMPORTS entries, from its imports as written (`(local name,
/// target, site)`, in order): one per local name, where its first import
/// put it, with the last import's target and site, as the import map and
/// the sites Python iterates hold them.
pub fn pending_imports(
    module_qn: &str,
    imports: Vec<(String, String, Site)>,
) -> Vec<PendingImport> {
    let mut order: Vec<String> = Vec::new();
    let mut bound: HashMap<String, (String, Site)> = HashMap::new();
    for (local, target, site) in imports {
        if bound.insert(local.clone(), (target, site)).is_none() {
            order.push(local);
        }
    }
    order
        .into_iter()
        .filter_map(|local| {
            let (full_name, site) = bound.remove(&local)?;
            // A wildcard's and a dot import's sentinel keys bind no name.
            let unnamed = local.starts_with(WILDCARD) || local.starts_with(DOT);
            let alias = (!unnamed).then_some(local);
            Some(PendingImport {
                module_qn: module_qn.to_owned(),
                full_name,
                site,
                alias,
            })
        })
        .collect()
}

/// Where a definition's members go once the fold has named it: its rows to
/// `rows`, its facts and declared types to `pending`.
pub struct Owner<'a> {
    pub label: Label,
    pub qualified_name: &'a str,
    pub module_qn: &'a str,
    pub path: &'a str,
}

impl Owner<'_> {
    /// The rows and pending facts of `members` (`emit_declared_parameters`,
    /// `emit_declared_fields`, `queue_type_facts`).
    pub fn add(&self, members: Members, rows: &mut Vec<Member>, pending: &mut Pending) {
        if let Some(facts) = members.facts {
            pending.type_facts.push(PendingFacts {
                label: self.label,
                qualified_name: self.qualified_name.to_owned(),
                module_qn: self.module_qn.to_owned(),
                path: self.path.to_owned(),
                facts,
            });
        }
        for parameter in members.parameters {
            let qualified_name = format!("{}{DOT}{}", self.qualified_name, parameter.index);
            let mut properties: Properties = vec![
                (NAME, Value::Text(parameter.name)),
                (INDEX, Value::Number(parameter.index)),
                (START_LINE, Value::Number(parameter.line)),
                (START_COL, Value::Number(parameter.column)),
                (IS_VARIADIC, Value::Bool(parameter.variadic)),
                (HAS_DEFAULT, Value::Bool(false)),
            ];
            if let Some(type_name) = parameter.type_name {
                properties.push((TYPE_NAME, Value::Text(type_name.clone())));
                pending
                    .parameter_types
                    .push(self.typed(&qualified_name, type_name));
            }
            rows.push(Member {
                owner_label: self.label,
                owner_qn: self.qualified_name.to_owned(),
                index: Some(parameter.index),
                row: NodeRow::new(PARAMETER, &qualified_name, properties),
            });
        }
        for field in members.fields {
            let qualified_name = format!("{}{DOT}{}", self.qualified_name, field.name);
            let mut properties: Properties = vec![
                (NAME, Value::Text(field.name)),
                (START_LINE, Value::Number(field.line)),
                (START_COL, Value::Number(field.column)),
                (MODIFIERS, Value::List(Vec::new())),
                (IS_STATIC, Value::Bool(false)),
            ];
            if let Some(type_name) = field.type_name {
                properties.push((TYPE_NAME, Value::Text(type_name.clone())));
                pending
                    .field_types
                    .push(self.typed(&qualified_name, type_name));
            }
            if let Some(docstring) = field.docstring {
                properties.push((DOCSTRING, Value::Text(docstring)));
            }
            rows.push(Member {
                owner_label: self.label,
                owner_qn: self.qualified_name.to_owned(),
                index: None,
                row: NodeRow::new(FIELD, &qualified_name, properties),
            });
        }
    }

    fn typed(&self, qualified_name: &str, type_name: String) -> PendingType {
        PendingType {
            qualified_name: qualified_name.to_owned(),
            module_qn: self.module_qn.to_owned(),
            type_name,
            path: self.path.to_owned(),
        }
    }
}
