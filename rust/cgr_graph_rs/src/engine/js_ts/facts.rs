//! What pass 2 holds of each JS/TS definition for after stage 6, and the
//! parameters, fields and enum variants it declares, computed where the
//! engine reads the file (docs/reports/PHASE4_JSTS.md, section 3, stage 4;
//! step 4c), as `engine::go::facts` computes Go's. Each is a port of the
//! Python that reads it, rule for rule:
//!
//! - a function's or method's type facts (`_extract_js_ts_type_facts` in
//!   `codebase_rag/parsers/type_facts.py`, as `queue_type_facts` holds them):
//!   its return annotation and one type per parameter, each past a type
//!   annotation's colon, with the span of each annotation, whose names
//!   `_mask_annotation_ast` blanks where they declare something rather than
//!   name a type (a property's name, a function type's parameter, a type
//!   parameter in scope, what `infer` binds, a string literal type's text),
//!   so the shared pass that turns them into RETURNS and ACCEPTS edges finds
//!   the same names at the same places;
//! - its parameters (`js_ts_declared_parameters` in
//!   `codebase_rag/parsers/parameter_nodes.py`): one slot per parameter, a
//!   TypeScript parameter unwrapped to its pattern, a destructuring pattern
//!   holding its place but no node, and `this` holding none;
//! - a class's or interface's fields (`js_declared_fields` and
//!   `ts_declared_fields` in `codebase_rag/parsers/field_nodes.py`), a
//!   TypeScript constructor's parameter properties among them, each with
//!   its keyword modifiers and doc comment;
//! - a TypeScript enum's members (`_ts_variants` in
//!   `codebase_rag/parsers/enum_variants.py`), a quoted one named by the
//!   string the runtime reads, each with its written value and doc comment;
//! - the file's constants (`_js_ts_constants` in
//!   `codebase_rag/parsers/constant_nodes.py`): each name a `const` at the
//!   module's own level binds, exported or ambient ones among them, with its
//!   declared type, its value as written when it is short enough and its
//!   declaration's doc comment.
//!
//! The extraction keeps them per definition, under the name the file's
//! registrations gave it (`Owner`), in the order pass 2 queues and writes
//! them; the rows (`rows`) add the IMPORTS entries the file's import tables
//! make. `codebase_rag/tests/test_js_ts_engine_definition_facts.py` holds
//! every one to what Python queues and writes.

use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use tree_sitter::Node;

use super::docs::{self, SiblingIndex};
use super::extract::{callable_property, Kind};
use super::imports::{ImportSite, Imports};
use super::loader::pattern_identifiers;
use super::props::{annotation_text, WRAPPED_PARAMETERS};
use super::syntax as sx;
use crate::engine::go::extract::{children, named_children, text};
use crate::engine::go::facts::{
    PendingFacts, PendingType, Span, TypeFacts, FIELD, HAS_DEFAULT, HAS_FIELD, HAS_PARAMETER,
    INDEX, IS_STATIC, IS_VARIADIC, PARAMETER, TYPE_NAME,
};
use crate::engine::go::props::{
    NodeRow, Properties, Value, DOCSTRING, MODIFIERS, MODULE, NAME, START_COL, START_LINE,
};
use crate::engine::ignore::python_str::strip;

#[cfg(test)]
mod tests;

/// `cs.NodeLabel.ENUM_VARIANT`, `cs.RelationshipType.HAS_VARIANT` and
/// `cs.KEY_VALUE`.
pub const ENUM_VARIANT: &str = "EnumVariant";
pub const HAS_VARIANT: &str = "HAS_VARIANT";
pub const VALUE: &str = "value";
/// `cs.NodeLabel.CONSTANT` and `cs.RelationshipType.DEFINES_CONSTANT`.
pub const CONSTANT: &str = "Constant";
pub const DEFINES_CONSTANT: &str = "DEFINES_CONSTANT";

/// What a type annotation opens with (`cs.CHAR_COLON`).
const COLON: char = ':';
/// Between a member's owner and its name or place (`cs.SEPARATOR_DOT`).
const DOT: &str = ".";
/// The name a TypeScript constructor is declared under, whose parameter
/// properties are fields.
const CONSTRUCTOR: &str = "constructor";
/// What a blanked byte becomes, and the one byte blanking keeps, so every
/// offset into a masked annotation is the source's.
const BLANK_BYTE: u8 = b' ';
const LINE_FEED: u8 = b'\n';
/// A JavaScript escape's letter that names a code point in hex
/// (`cs.JS_HEX_ESCAPE_PREFIXES`), the braces of `\u{...}`, and what each
/// letter escape stands for (`cs.JS_CHAR_ESCAPES`).
pub const HEX_ESCAPE_PREFIXES: [char; 2] = ['u', 'x'];
const BRACES: [char; 2] = ['{', '}'];
pub const CHAR_ESCAPES: [(&str, &str); 7] = [
    ("b", "\u{8}"),
    ("f", "\u{c}"),
    ("n", "\n"),
    ("r", "\r"),
    ("t", "\t"),
    ("v", "\u{b}"),
    ("0", "\0"),
];
/// What follows a backslash that continues a line
/// (`cs.JS_LINE_CONTINUATIONS`).
pub const LINE_CONTINUATIONS: [&str; 5] = ["\n", "\r\n", "\r", "\u{2028}", "\u{2029}"];

/// The graph's names the members carry beyond Go's (`go::facts::NAMES`),
/// each as `(name in codebase_rag/constants, value)`, which the Python
/// suite holds to the constants.
pub const NAMES: &[(&str, &str)] = &[
    ("ENUM_VARIANT", ENUM_VARIANT),
    ("HAS_VARIANT", HAS_VARIANT),
    ("KEY_VALUE", VALUE),
    ("CONSTANT", CONSTANT),
    ("DEFINES_CONSTANT", DEFINES_CONSTANT),
    ("CHAR_COLON", ":"),
];

/// The node kinds `_mask_annotation_ast` and the member readers name that no
/// JS/TS tree holds: other languages' (Go's field and parameter
/// declarations and type parameter lists, Rust's lifetimes and scoped
/// types, Python's strings, splats and attributes, C#'s and PHP's qualified
/// names, the `modifiers` wrapper of the C family). A test asks each of the
/// three compiled grammars for each, so the port's reading of JS/TS's own
/// is the whole of what Python reads in a JS/TS tree.
pub const OTHER_LANGUAGES_KINDS: &[&str] = &[
    "field_identifier",
    "lifetime",
    "string_content",
    "rest_parameter",
    "parameter_declaration",
    "parameter",
    "type_binding",
    "tuple_element",
    "scoped_type_identifier",
    "qualified_type",
    "qualified_name",
    "alias_qualified_name",
    "attribute",
    "type_parameter_list",
    "type_parameter_declaration",
    "list_splat_pattern",
    "dictionary_splat_pattern",
    "constrained_type",
    "modifiers",
];

/// The names an annotation's masking blanks wherever they are
/// (`_DECLARED_NAME_NODE_TYPES`), JS/TS's of them.
const DECLARED_NAMES: [&str; 3] = [
    sx::PROPERTY_IDENTIFIER,
    sx::SHORTHAND_PROPERTY_IDENTIFIER,
    sx::STRING_FRAGMENT,
];
/// What declares type parameters its own children see
/// (`_SCOPED_TYPE_PARAM_PARENTS`).
const SCOPED_TYPE_PARAMETERS: [&str; 5] = [
    sx::FUNCTION_TYPE,
    sx::CONSTRUCTOR_TYPE,
    sx::CONSTRUCT_SIGNATURE,
    sx::CALL_SIGNATURE,
    sx::METHOD_SIGNATURE,
];
/// What a name is the member part of rather than a type in scope
/// (`_QUALIFIED_PARENT_TYPES`), JS/TS's of them.
const QUALIFIED_PARENTS: [&str; 2] = [sx::NESTED_TYPE_IDENTIFIER, sx::TYPE_QUERY];
/// The keywords a JavaScript field's and a TypeScript field's modifiers
/// are read from (`_JS_KEYWORDS`, `_TS_KEYWORDS`).
const JS_KEYWORDS: [&str; 1] = [sx::STATIC];
const TS_KEYWORDS: [&str; 5] = [
    sx::STATIC,
    sx::READONLY,
    sx::ABSTRACT,
    sx::DECLARE,
    sx::OVERRIDE,
];

/// The capture groups that ask pass 2 for members: `parameters` writes each
/// callable's Parameter nodes, `fields` each class's and interface's Field
/// nodes, `variants` (`enum_variants`) each enum's EnumVariant nodes,
/// `constants` each module's Constant nodes, with how many characters a
/// value may have to be kept (`cs.CONSTANT_VALUE_MAX_CHARS`). And what it is
/// asked to leave out: `no_local_methods`, the methods of a class in a
/// function's body (`CGR_CAPTURE_LOCAL_DEFINITIONS=false`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Groups {
    pub parameters: bool,
    pub fields: bool,
    pub variants: bool,
    pub constants: Option<usize>,
    pub no_local_methods: bool,
}

/// One parameter as the source declares it (`DeclaredParameter`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeclaredParameter {
    pub name: String,
    pub index: usize,
    pub line: usize,
    pub column: usize,
    pub type_name: Option<String>,
    pub variadic: bool,
    pub default: bool,
}

/// One field as a class or interface declares it (`DeclaredField`), with
/// its declaration's doc comment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeclaredField {
    pub name: String,
    pub line: usize,
    pub column: usize,
    pub type_name: Option<String>,
    pub modifiers: Vec<String>,
    pub is_static: bool,
    pub docstring: Option<String>,
}

/// One member of an enum (`DeclaredVariant`), with its written value and
/// doc comment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeclaredVariant {
    pub name: String,
    pub line: usize,
    pub column: usize,
    pub value: Option<String>,
    pub docstring: Option<String>,
}

/// One name a module-level `const` binds (`DeclaredConstant`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeclaredConstant {
    pub name: String,
    pub line: usize,
    pub column: usize,
    pub type_name: Option<String>,
    pub value: Option<String>,
    pub docstring: Option<String>,
}

/// What one definition contributes beyond its own node: its type facts,
/// when pass 2 queues any (`queue_type_facts`), and its parameters, fields
/// and enum variants, when their groups are on.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Members {
    pub facts: Option<TypeFacts>,
    pub parameters: Vec<DeclaredParameter>,
    pub fields: Vec<DeclaredField>,
    pub variants: Vec<DeclaredVariant>,
}

/// What declares a member: a parameter's edge carries its place
/// (`HAS_PARAMETER {index}`), an enum variant's its position among the
/// enum's (`HAS_VARIANT {index}`), a field's and a constant's nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Edge {
    Parameter(usize),
    Field,
    Variant(usize),
    Constant,
}

impl Edge {
    /// The relationship type, and the properties Python passes it.
    pub fn relationship(self) -> (&'static str, Option<Properties>) {
        match self {
            Edge::Parameter(index) => (HAS_PARAMETER, Some(vec![(INDEX, Value::Number(index))])),
            Edge::Field => (HAS_FIELD, None),
            Edge::Variant(index) => (HAS_VARIANT, Some(vec![(INDEX, Value::Number(index))])),
            Edge::Constant => (DEFINES_CONSTANT, None),
        }
    }
}

/// A Parameter, Field, EnumVariant or Constant row and what declares it, under the
/// label pass 2 gives its owner.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Member {
    pub owner_label: &'static str,
    pub owner_qn: String,
    pub edge: Edge,
    pub row: NodeRow,
}

/// An IMPORTS entry as pass 2 queues it (`DeferredImportEdge`), the
/// importing module's: the target, and the site of the binding or
/// side-effect import that wrote it, None for the CommonJS destructuring
/// fallback's, which records none.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingImport {
    pub full_name: String,
    pub site: Option<ImportSite>,
}

/// What pass 2 holds of a JS/TS file for after stage 6, each list in the
/// order Python queues it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Pending {
    pub type_facts: Vec<PendingFacts>,
    pub parameter_types: Vec<PendingType>,
    pub field_types: Vec<PendingType>,
    pub imports: Vec<PendingImport>,
}

// ------------------------------------------------------------ type facts

/// `extract_type_facts(node, JS)`, or None where `queue_type_facts` queues
/// nothing: no return annotation and no parameter types.
pub fn type_facts(node: Node<'_>, source: &[u8]) -> Option<TypeFacts> {
    let returned = node.child_by_field_name(sx::FIELD_RETURN_TYPE);
    let return_type = Some(annotation_text(returned, source)).filter(|written| !written.is_empty());
    let return_span = return_type
        .as_ref()
        .and(returned)
        .and_then(|returned| span(returned, source));
    let mut facts = TypeFacts {
        return_type,
        param_types: None,
        return_span,
        param_spans: None,
    };
    if let Some(params) = node.child_by_field_name(sx::FIELD_PARAMETERS) {
        let mut types = Vec::new();
        let mut spans = Vec::new();
        for child in named_children(params) {
            let annotation = WRAPPED_PARAMETERS
                .contains(&child.kind())
                .then(|| child.child_by_field_name(sx::FIELD_TYPE))
                .flatten();
            types.push(annotation_text(annotation, source));
            spans.push(annotation.and_then(|annotation| span(annotation, source)));
        }
        facts.param_types = Some(types);
        facts.param_spans = Some(spans);
    }
    let queued = facts.return_type.is_some()
        || facts
            .param_types
            .as_ref()
            .is_some_and(|types| !types.is_empty());
    queued.then_some(facts)
}

/// `_node_span`: an annotation with text, masked, and its start.
fn span(node: Node<'_>, source: &[u8]) -> Option<Span> {
    if strip(&text(node, source)).is_empty() {
        return None;
    }
    let point = node.start_position();
    Some(Span {
        text: masked(node, source),
        row: point.row,
        column: point.column,
    })
}

/// The type parameters a node's children see, shared down the walk until
/// one of them declares more, and asked by name as Python's frozenset is:
/// a declaration of many type parameters used many times costs the
/// product of the two when each use is held to each name in turn.
type Shadowed = Rc<HashSet<String>>;

/// `_mask_annotation_ast` for a JS/TS annotation: its bytes with each name
/// that declares something blanked in place, decoded as Python decodes them.
/// Blanking is the same in any order, so the walk's own stack keeps no
/// order of Python's.
pub fn masked(node: Node<'_>, source: &[u8]) -> String {
    let base = node.start_byte();
    let mut buf = source[node.byte_range()].to_vec();
    let mut stack: Vec<(Node<'_>, Shadowed)> =
        vec![(node, Rc::new(enclosing_type_params(node, source)))];
    while let Some((current, shadowed)) = stack.pop() {
        if DECLARED_NAMES.contains(&current.kind()) || is_shadowed(current, &shadowed, source) {
            blank(&mut buf, base, current);
            continue;
        }
        if current.kind() == sx::INFER_TYPE {
            if let Some((first, rest)) = named_children(current).split_first() {
                blank(&mut buf, base, *first);
                stack.extend(rest.iter().map(|child| (*child, Rc::clone(&shadowed))));
            }
            continue;
        }
        let mut declared = Vec::new();
        for field in declared_name_fields(current.kind()) {
            let mut cursor = current.walk();
            for target in current.children_by_field_name(field, &mut cursor) {
                blank(&mut buf, base, target);
                declared.push(target.id());
            }
        }
        let scope = child_scope(current, &shadowed, source);
        for child in named_children(current) {
            if declared.contains(&child.id()) {
                continue;
            }
            let seen = match &scope {
                Some(scope) if scope.holds(child) => Rc::clone(&scope.names),
                _ => Rc::clone(&shadowed),
            };
            stack.push((child, seen));
        }
    }
    String::from_utf8_lossy(&buf).into_owned()
}

/// `_DECLARED_NAME_FIELDS`, JS/TS's of them: the fields whose nodes a
/// declaration names rather than types.
fn declared_name_fields(kind: &str) -> &'static [&'static str] {
    match kind {
        sx::REQUIRED_PARAMETER | sx::OPTIONAL_PARAMETER => &[sx::FIELD_PATTERN, sx::FIELD_NAME],
        sx::INDEX_SIGNATURE | sx::TYPE_PARAMETER | sx::MAPPED_TYPE_CLAUSE => &[sx::FIELD_NAME],
        _ => &[],
    }
}

/// `_blank_bytes`: each byte of `node` but a line feed made a space.
fn blank(buf: &mut [u8], base: usize, node: Node<'_>) {
    let end = node.end_byte().saturating_sub(base).min(buf.len());
    let begin = node.start_byte().saturating_sub(base).min(end);
    for byte in &mut buf[begin..end] {
        if *byte != LINE_FEED {
            *byte = BLANK_BYTE;
        }
    }
}

/// `_text`: a node's stripped text, or "" for none.
fn stripped(node: Option<Node<'_>>, source: &[u8]) -> String {
    node.map(|node| strip(&text(node, source)).to_owned())
        .unwrap_or_default()
}

/// `_is_shadowed_type_ref`: a use of a type parameter in scope, not the
/// member part of a qualified name.
fn is_shadowed(node: Node<'_>, shadowed: &HashSet<String>, source: &[u8]) -> bool {
    if shadowed.is_empty() || !matches!(node.kind(), sx::TYPE_IDENTIFIER | sx::IDENTIFIER) {
        return false;
    }
    if node
        .parent()
        .is_some_and(|parent| QUALIFIED_PARENTS.contains(&parent.kind()))
    {
        return false;
    }
    let name = stripped(Some(node), source);
    shadowed.contains(&name)
}

/// `_type_param_names_from_list`: the names a `type_parameters` list
/// declares. Its entries are each a `type_parameter`; Python's other
/// entries are other languages' (`OTHER_LANGUAGES_KINDS`) and Python's
/// `type`, which no JS/TS list holds.
fn list_names(list: Option<Node<'_>>, source: &[u8]) -> Vec<String> {
    let Some(list) = list else {
        return Vec::new();
    };
    named_children(list)
        .into_iter()
        .filter(|param| param.kind() == sx::TYPE_PARAMETER)
        .filter_map(|param| {
            let target = param.child_by_field_name(sx::FIELD_NAME).or_else(|| {
                named_children(param)
                    .into_iter()
                    .find(|child| child.kind() == sx::TYPE_IDENTIFIER)
            });
            Some(stripped(target, source)).filter(|name| !name.is_empty())
        })
        .collect()
}

/// `_enclosing_type_params`: the type parameters every declaration around
/// `node` declares. A JS/TS declaration holds them in its `type_parameters`
/// field, and one the parser gave up on among its children. No JS/TS grammar
/// has the `type_parameter_list` Python looks for there too.
fn enclosing_type_params(node: Node<'_>, source: &[u8]) -> HashSet<String> {
    let mut names = HashSet::new();
    let mut current = node.parent();
    while let Some(ancestor) = current {
        let declared = ancestor
            .child_by_field_name(sx::FIELD_TYPE_PARAMETERS)
            .or_else(|| {
                named_children(ancestor)
                    .into_iter()
                    .find(|child| child.kind() == sx::TYPE_PARAMETERS)
            });
        names.extend(list_names(declared, source));
        current = ancestor.parent();
    }
    names
}

/// `_collect_infer_names`: what each `infer` in a conditional type's tested
/// type binds, but a nested conditional type's.
fn infer_names(node: Option<Node<'_>>, source: &[u8]) -> Vec<String> {
    let mut names = Vec::new();
    let mut stack: Vec<Node<'_>> = node.into_iter().collect();
    while let Some(current) = stack.pop() {
        match current.kind() {
            sx::CONDITIONAL_TYPE => {}
            sx::INFER_TYPE => {
                let named = named_children(current);
                if let Some((first, rest)) = named.split_first() {
                    let name = stripped(Some(*first), source);
                    if !name.is_empty() {
                        names.push(name);
                    }
                    stack.extend(rest.iter().copied());
                }
            }
            _ => stack.extend(named_children(current)),
        }
    }
    names
}

/// What `current` declares for its children to see besides `shadowed`
/// (`_child_shadowed_names`): `names`, seen by all of them but one
/// (`except`), or by one alone (`only`).
struct Scope {
    names: Shadowed,
    only: Option<usize>,
    except: Option<usize>,
}

impl Scope {
    /// Whether `child` sees the names.
    fn holds(&self, child: Node<'_>) -> bool {
        self.only.is_none_or(|only| only == child.id()) && self.except != Some(child.id())
    }
}

/// `_child_shadowed_names` for every child of `current` at once: the type
/// parameters a function type or signature declares, for each child; a
/// mapped type's key, for each child of an index signature but the mapped
/// clause, and for the clause's `as` alias; a conditional type's `infer`
/// names, for its true branch. None where `current` declares none, as its
/// children then see what it does.
fn child_scope(current: Node<'_>, shadowed: &Shadowed, source: &[u8]) -> Option<Scope> {
    let named =
        |node: Option<Node<'_>>| Some(stripped(node, source)).filter(|name| !name.is_empty());
    let (extra, only, except) = match current.kind() {
        kind if SCOPED_TYPE_PARAMETERS.contains(&kind) => (
            list_names(
                current.child_by_field_name(sx::FIELD_TYPE_PARAMETERS),
                source,
            ),
            None,
            None,
        ),
        sx::INDEX_SIGNATURE => {
            let mapped = named_children(current)
                .into_iter()
                .find(|found| found.kind() == sx::MAPPED_TYPE_CLAUSE)?;
            let name = named(mapped.child_by_field_name(sx::FIELD_NAME))?;
            (vec![name], None, Some(mapped.id()))
        }
        sx::MAPPED_TYPE_CLAUSE => {
            let alias = current.child_by_field_name(sx::FIELD_ALIAS)?;
            let name = named(current.child_by_field_name(sx::FIELD_NAME))?;
            (vec![name], Some(alias.id()), None)
        }
        sx::CONDITIONAL_TYPE => {
            let consequence = current.child_by_field_name(sx::FIELD_CONSEQUENCE)?;
            (
                infer_names(current.child_by_field_name(sx::FIELD_RIGHT), source),
                Some(consequence.id()),
                None,
            )
        }
        _ => return None,
    };
    if extra.is_empty() {
        return None;
    }
    let mut names = shadowed.as_ref().clone();
    names.extend(extra);
    Some(Scope {
        names: Rc::new(names),
        only,
        except,
    })
}

// ------------------------------------------------------------ parameters

/// `_Slots`: each slot's place, whether or not it declares a parameter.
#[derive(Default)]
struct Slots {
    declared: Vec<DeclaredParameter>,
    index: usize,
}

impl Slots {
    /// One slot: a parameter when `name` binds a name, a bare place
    /// otherwise.
    fn add(
        &mut self,
        name: Option<Node<'_>>,
        type_name: Option<String>,
        (variadic, default): (bool, bool),
        source: &[u8],
    ) {
        if let Some(name) = name {
            let written = text(name, source);
            if !written.is_empty() {
                let start = name.start_position();
                self.declared.push(DeclaredParameter {
                    name: written,
                    index: self.index,
                    line: start.row + 1,
                    column: start.column,
                    type_name: type_name.filter(|written| !written.is_empty()),
                    variadic,
                    default,
                });
            }
        }
        self.index += 1;
    }

    /// A slot that binds no single name.
    fn skip(&mut self) {
        self.index += 1;
    }
}

/// `js_ts_declared_parameters`: each parameter in order, a TypeScript one
/// unwrapped to its pattern, which lets `...rest: T[]` be variadic, `c: T
/// = 1` have a default and a `this: T` parameter hold no slot; a
/// single-parameter arrow (`x => x`) has a `parameter` field and no list.
pub fn declared_parameters(node: Node<'_>, source: &[u8]) -> Vec<DeclaredParameter> {
    let mut slots = Slots::default();
    let Some(params) = node.child_by_field_name(sx::FIELD_PARAMETERS) else {
        let single = node
            .child_by_field_name(sx::FIELD_PARAMETER)
            .filter(|single| single.kind() == sx::IDENTIFIER);
        if single.is_some() {
            slots.add(single, None, (false, false), source);
        }
        return slots.declared;
    };
    for child in named_children(params) {
        slot(child, &mut slots, None, false, source);
    }
    slots.declared
}

/// `_js_ts_slot`.
fn slot(
    node: Node<'_>,
    slots: &mut Slots,
    type_name: Option<String>,
    default: bool,
    source: &[u8],
) {
    match node.kind() {
        sx::IDENTIFIER => slots.add(Some(node), type_name, (false, default), source),
        sx::REQUIRED_PARAMETER | sx::OPTIONAL_PARAMETER => typed_slot(node, slots, source),
        sx::ASSIGNMENT_PATTERN => match node
            .child_by_field_name(sx::FIELD_LEFT)
            .filter(|left| left.kind() == sx::IDENTIFIER)
        {
            Some(left) => slots.add(Some(left), type_name, (false, true), source),
            None => slots.skip(),
        },
        sx::REST_PATTERN => {
            let name = named_children(node)
                .into_iter()
                .find(|child| child.kind() == sx::IDENTIFIER);
            slots.add(name, type_name, (true, false), source);
        }
        sx::OBJECT_PATTERN | sx::ARRAY_PATTERN => slots.skip(),
        // `this`, a comment: no slot.
        _ => {}
    }
}

/// `_js_ts_typed_slot`: a TypeScript parameter's pattern, with the type its
/// annotation names past the colon and whether it has a default.
fn typed_slot(node: Node<'_>, slots: &mut Slots, source: &[u8]) {
    let Some(pattern) = node.child_by_field_name(sx::FIELD_PATTERN) else {
        slots.skip();
        return;
    };
    let type_name = node
        .child_by_field_name(sx::FIELD_TYPE)
        .map(|annotation| text(annotation, source))
        .filter(|raw| !raw.is_empty())
        .map(|raw| strip(raw.trim_start_matches(COLON)).to_owned());
    let default = node.child_by_field_name(sx::FIELD_VALUE).is_some();
    slot(pattern, slots, type_name, default, source);
}

// ---------------------------------------------------------------- fields

/// `_keyword_modifiers`: the keyword children of `node` among `keywords`,
/// and its accessibility modifier, in order.
fn keyword_modifiers(node: Node<'_>, keywords: &[&str], source: &[u8]) -> Vec<String> {
    children(node)
        .into_iter()
        .filter(|child| {
            keywords.contains(&child.kind()) || child.kind() == sx::ACCESSIBILITY_MODIFIER
        })
        .map(|child| text(child, source))
        .filter(|written| !written.is_empty())
        .collect()
}

/// `_ts_annotation_text`: the first named node of a `type` field, as
/// written, or None.
fn annotation_type(node: Node<'_>, source: &[u8]) -> Option<String> {
    let annotation = node.child_by_field_name(sx::FIELD_TYPE)?;
    let inner = children(annotation)
        .into_iter()
        .find(|child| child.is_named())?;
    Some(text(inner, source)).filter(|written| !written.is_empty())
}

/// Where a class declares a field: the node that names it, the declaration,
/// and what its keywords say.
pub struct FieldNode<'t> {
    name: Node<'t>,
    pub node: Node<'t>,
    modifiers: Vec<String>,
    pub is_static: bool,
}

impl FieldNode<'_> {
    pub fn name(&self, source: &[u8]) -> String {
        text(self.name, source)
    }
}

/// `js_declared_fields` for JavaScript, `ts_declared_fields` for
/// TypeScript and TSX: each field declaration in the body of `class` (a
/// TypeScript interface's property signatures among them), then, for
/// TypeScript, each constructor parameter a modifier makes a property.
/// One with no name is none.
pub fn field_nodes<'t>(class: Node<'t>, typescript: bool, source: &[u8]) -> Vec<FieldNode<'t>> {
    let Some(body) = class.child_by_field_name(sx::FIELD_BODY) else {
        return Vec::new();
    };
    let (kinds, name_field, keywords): (&[&str], &str, &[&str]) = if typescript {
        (
            &[sx::PUBLIC_FIELD_DEFINITION, sx::PROPERTY_SIGNATURE],
            sx::FIELD_NAME,
            &TS_KEYWORDS,
        )
    } else {
        (&[sx::FIELD_DEFINITION], sx::FIELD_PROPERTY, &JS_KEYWORDS)
    };
    let members = children(body);
    let mut fields: Vec<FieldNode<'t>> = members
        .iter()
        // A property holding a function is a method of the type.
        .filter(|member| kinds.contains(&member.kind()) && !callable_property(**member))
        .filter_map(|member| {
            let modifiers = keyword_modifiers(*member, keywords, source);
            Some(FieldNode {
                name: member.child_by_field_name(name_field)?,
                node: *member,
                is_static: modifiers.iter().any(|modifier| modifier == sx::STATIC),
                modifiers,
            })
        })
        .collect();
    if typescript {
        fields.extend(
            constructor_parameters(&members, source)
                .into_iter()
                .filter(|param| WRAPPED_PARAMETERS.contains(&param.kind()))
                .filter_map(|param| {
                    let modifiers = keyword_modifiers(param, &TS_KEYWORDS, source);
                    if modifiers.is_empty() {
                        return None;
                    }
                    Some(FieldNode {
                        name: param.child_by_field_name(sx::FIELD_PATTERN)?,
                        node: param,
                        modifiers,
                        is_static: false,
                    })
                }),
        );
    }
    fields.retain(|field| !field.name(source).is_empty());
    fields
}

/// Each field of a class with its type and documentation, for the graph.
pub fn declared_fields<'t>(
    class: Node<'t>,
    typescript: bool,
    source: &[u8],
    siblings: &SiblingIndex<'t>,
) -> Vec<DeclaredField> {
    field_nodes(class, typescript, source)
        .into_iter()
        .map(|field| {
            let start = field.name.start_position();
            DeclaredField {
                name: field.name(source),
                line: start.row + 1,
                column: start.column,
                type_name: annotation_type(field.node, source),
                modifiers: field.modifiers,
                is_static: field.is_static,
                docstring: docs::definition_docstring(field.node, source, siblings)
                    .filter(|doc| !doc.is_empty()),
            }
        })
        .collect()
}

/// `_constructor_parameters`: every child of each `constructor` method's
/// parameter list among `members`.
fn constructor_parameters<'t>(members: &[Node<'t>], source: &[u8]) -> Vec<Node<'t>> {
    members
        .iter()
        .filter(|member| member.kind() == sx::METHOD_DEFINITION)
        .filter(|member| {
            member
                .child_by_field_name(sx::FIELD_NAME)
                .is_some_and(|name| text(name, source) == CONSTRUCTOR)
        })
        .filter_map(|member| member.child_by_field_name(sx::FIELD_PARAMETERS))
        .flat_map(children)
        .collect()
}

// -------------------------------------------------------------- variants

/// `_ts_variants`: each member of a TypeScript enum's body, bare or
/// assigned, named by its own text or a quoted name's value.
pub fn declared_variants<'t>(
    enumeration: Node<'t>,
    source: &[u8],
    siblings: &SiblingIndex<'t>,
) -> Vec<DeclaredVariant> {
    let Some(body) = enumeration
        .child_by_field_name(sx::FIELD_BODY)
        .filter(|body| body.kind() == sx::ENUM_BODY)
    else {
        return Vec::new();
    };
    named_children(body)
        .into_iter()
        .filter_map(|member| {
            let name = match member.kind() {
                sx::PROPERTY_IDENTIFIER | sx::STRING => Some(member),
                sx::ENUM_ASSIGNMENT => member.child_by_field_name(sx::FIELD_NAME),
                _ => None,
            }?;
            let written = member_name(name, source);
            if written.is_empty() {
                return None;
            }
            let start = name.start_position();
            Some(DeclaredVariant {
                name: written,
                line: start.row + 1,
                column: start.column,
                value: written_value(member, source),
                docstring: docs::definition_docstring(member, source, siblings)
                    .filter(|doc| !doc.is_empty()),
            })
        })
        .collect()
}

/// `_ts_member_name`: a quoted member's name is the string the runtime
/// reads, `"ab"` is `ab`; any other's its text.
fn member_name(name: Node<'_>, source: &[u8]) -> String {
    if name.kind() != sx::STRING {
        return text(name, source);
    }
    // Escapes name UTF-16 code units, so a surrogate pair joins into one
    // character and a lone surrogate reads as U+FFFD, as Python's
    // round trip through UTF-16 reads them.
    let mut units: Vec<u16> = Vec::new();
    for part in named_children(name) {
        let written = text(part, source);
        if written.is_empty() {
            continue;
        }
        match part.kind() {
            sx::STRING_FRAGMENT => units.extend(written.encode_utf16()),
            sx::ESCAPE_SEQUENCE => escape_units(&written, &mut units),
            _ => {}
        }
    }
    char::decode_utf16(units)
        .map(|unit| unit.unwrap_or(char::REPLACEMENT_CHARACTER))
        .collect()
}

/// `_js_escape_value`: the UTF-16 code units one escape stands for: a code
/// point named in hex, nothing for a line continuation, a letter's control
/// character, else the escaped character itself; the escape as written
/// when its code point is past Unicode's.
fn escape_units(escape: &str, units: &mut Vec<u16>) {
    let body = escape.get(1..).unwrap_or_default();
    let mut letters = body.chars();
    let hex = letters
        .next()
        .is_some_and(|letter| HEX_ESCAPE_PREFIXES.contains(&letter))
        && body.chars().count() > 1;
    if hex {
        let digits = letters.as_str().trim_matches(&BRACES[..]);
        match u32::from_str_radix(digits, 16) {
            Ok(code) if code <= 0xFFFF => units.push(code as u16),
            Ok(code) => match char::from_u32(code) {
                Some(found) => units.extend(found.encode_utf16(&mut [0; 2]).iter()),
                None => units.extend(escape.encode_utf16()),
            },
            Err(_) => units.extend(escape.encode_utf16()),
        }
        return;
    }
    if LINE_CONTINUATIONS.contains(&body) {
        return;
    }
    let value = CHAR_ESCAPES
        .iter()
        .find(|(letter, _)| *letter == body)
        .map_or(body, |(_, value)| value);
    units.extend(value.encode_utf16());
}

/// `_written_value`: the node after a member's `=`, as written, or None.
fn written_value(member: Node<'_>, source: &[u8]) -> Option<String> {
    let mut seen_equals = false;
    for child in children(member) {
        if seen_equals && child.is_named() {
            return Some(text(child, source));
        }
        if child.kind() == sx::EQUALS {
            seen_equals = true;
        }
    }
    None
}

// ------------------------------------------------------------- constants

/// `_js_const_statement`: the `const` declaration a statement at the
/// module's own level is, or exports, or declares as ambient.
fn const_statement(outer: Node<'_>) -> Option<Node<'_>> {
    let mut statement = outer;
    if statement.kind() == sx::EXPORT_STATEMENT {
        statement = statement.child_by_field_name(sx::FIELD_DECLARATION)?;
    }
    if statement.kind() == sx::AMBIENT_DECLARATION {
        statement = named_children(statement)
            .into_iter()
            .find(|child| child.kind() == sx::LEXICAL_DECLARATION)?;
    }
    let is_const = statement.kind() == sx::LEXICAL_DECLARATION
        && statement
            .child_by_field_name(sx::FIELD_KIND)
            .is_some_and(|kind| kind.kind() == sx::CONST);
    is_const.then_some(statement)
}

/// `_js_ts_constants`: each name a `const` at the module's own level binds,
/// in source order but for a pattern's, which Python takes from its last. A
/// pattern's value and type describe the whole object, so the names it binds
/// have none. A value of more than `limit` characters is left out rather than
/// cut.
pub fn declared_constants<'t>(
    root: Node<'t>,
    source: &[u8],
    siblings: &SiblingIndex<'t>,
    limit: usize,
) -> Vec<DeclaredConstant> {
    let mut found = Vec::new();
    for statement in named_children(root).into_iter().filter_map(const_statement) {
        let docstring =
            docs::definition_docstring(statement, source, siblings).filter(|doc| !doc.is_empty());
        for binding in named_children(statement)
            .into_iter()
            .filter(|child| child.kind() == sx::VARIABLE_DECLARATOR)
        {
            let target = binding.child_by_field_name(sx::FIELD_NAME);
            let direct = target.is_some_and(|target| target.kind() == sx::IDENTIFIER);
            let of_the_name = Some(binding).filter(|_| direct);
            let type_name = of_the_name.and_then(|binding| annotation_type(binding, source));
            let value = of_the_name
                .and_then(|binding| binding.child_by_field_name(sx::FIELD_VALUE))
                .map(|value| strip(&text(value, source)).to_owned())
                .filter(|value| !value.is_empty() && value.chars().count() <= limit);
            found.extend(
                pattern_identifiers(target)
                    .into_iter()
                    .filter(|name| !name.is_missing())
                    .map(|name| DeclaredConstant {
                        name: text(name, source),
                        line: name.start_position().row + 1,
                        column: name.start_position().column,
                        type_name: type_name.clone(),
                        value: value.clone(),
                        docstring: docstring.clone(),
                    }),
            );
        }
    }
    found.retain(|constant| !constant.name.is_empty());
    found
}

/// The rows `emit_constant_rows` writes for a module's constants: one for
/// each name, where it is first bound, and all of it as its last binding
/// has it.
pub fn constant_members(module_qn: &str, declared: Vec<DeclaredConstant>) -> Vec<Member> {
    let mut places: HashMap<String, usize> = HashMap::new();
    let mut last: Vec<DeclaredConstant> = Vec::new();
    for constant in declared {
        match places.get(&constant.name) {
            Some(place) => last[*place] = constant,
            None => {
                places.insert(constant.name.clone(), last.len());
                last.push(constant);
            }
        }
    }
    last.into_iter()
        .map(|constant| {
            let qualified_name = format!("{module_qn}{DOT}{}", constant.name);
            let mut properties: Properties = vec![
                (NAME, Value::Text(constant.name)),
                (START_LINE, Value::Number(constant.line)),
                (START_COL, Value::Number(constant.column)),
            ];
            let optional = [
                (TYPE_NAME, constant.type_name),
                (DOCSTRING, constant.docstring),
                (VALUE, constant.value),
            ];
            properties.extend(
                optional
                    .into_iter()
                    .filter_map(|(key, written)| Some((key, Value::Text(written?)))),
            );
            Member {
                owner_label: MODULE,
                owner_qn: module_qn.to_owned(),
                edge: Edge::Constant,
                row: NodeRow::new(CONSTANT, &qualified_name, properties),
            }
        })
        .collect()
}

// ------------------------------------------------------------ the owners

/// What a function or method contributes (`_register_function`,
/// `ingest_method`): its type facts, and its parameters with the
/// `parameters` group on.
pub fn callable(node: Node<'_>, source: &[u8], groups: Groups) -> Members {
    Members {
        facts: type_facts(node, source),
        parameters: if groups.parameters {
            declared_parameters(node, source)
        } else {
            Vec::new()
        },
        ..Members::default()
    }
}

/// What a class, interface, enum, type alias or namespace contributes
/// (`emit_declared_fields`, `emit_declared_variants`): its fields with the
/// `fields` group on, and an enum's members with the `enum_variants` group
/// on. JavaScript reads no enum.
pub fn declaration<'t>(
    node: Node<'t>,
    kind: Kind,
    typescript: bool,
    (source, siblings): (&[u8], &SiblingIndex<'t>),
    groups: Groups,
) -> Members {
    Members {
        fields: if groups.fields {
            declared_fields(node, typescript, source, siblings)
        } else {
            Vec::new()
        },
        variants: if groups.variants && typescript && kind == Kind::Enum {
            declared_variants(node, source, siblings)
        } else {
            Vec::new()
        },
        ..Members::default()
    }
}

/// Where a definition's members go once the file's registrations have
/// named it: its rows and what declares each, its facts and declared
/// types.
pub struct Owner<'a> {
    pub kind: Kind,
    pub qualified_name: &'a str,
    pub module_qn: &'a str,
    pub path: &'a str,
}

impl Owner<'_> {
    /// The rows and pending facts of `members`, in the order pass 2 writes
    /// and queues them (`queue_type_facts`, `emit_declared_parameters`,
    /// `emit_declared_fields`, `emit_declared_variants`).
    pub fn add(&self, members: Members, rows: &mut Vec<Member>, pending: &mut Pending) {
        if let Some(facts) = members.facts {
            pending.type_facts.push(PendingFacts {
                label: self.kind.registry_label(),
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
                (HAS_DEFAULT, Value::Bool(parameter.default)),
            ];
            if let Some(type_name) = parameter.type_name {
                properties.push((TYPE_NAME, Value::Text(type_name.clone())));
                pending
                    .parameter_types
                    .push(self.typed(&qualified_name, type_name));
            }
            rows.push(self.member(
                Edge::Parameter(parameter.index),
                NodeRow::new(PARAMETER, &qualified_name, properties),
            ));
        }
        for field in members.fields {
            let qualified_name = format!("{}{DOT}{}", self.qualified_name, field.name);
            let mut properties: Properties = vec![
                (NAME, Value::Text(field.name)),
                (START_LINE, Value::Number(field.line)),
                (START_COL, Value::Number(field.column)),
                (MODIFIERS, Value::List(field.modifiers)),
                (IS_STATIC, Value::Bool(field.is_static)),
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
            rows.push(self.member(
                Edge::Field,
                NodeRow::new(FIELD, &qualified_name, properties),
            ));
        }
        for (index, variant) in members.variants.into_iter().enumerate() {
            let qualified_name = format!("{}{DOT}{}", self.qualified_name, variant.name);
            let mut properties: Properties = vec![
                (NAME, Value::Text(variant.name)),
                (START_LINE, Value::Number(variant.line)),
                (START_COL, Value::Number(variant.column)),
                (INDEX, Value::Number(index)),
            ];
            if let Some(value) = variant.value {
                properties.push((VALUE, Value::Text(value)));
            }
            if let Some(docstring) = variant.docstring {
                properties.push((DOCSTRING, Value::Text(docstring)));
            }
            rows.push(self.member(
                Edge::Variant(index),
                NodeRow::new(ENUM_VARIANT, &qualified_name, properties),
            ));
        }
    }

    fn member(&self, edge: Edge, row: NodeRow) -> Member {
        Member {
            owner_label: self.kind.label(),
            owner_qn: self.qualified_name.to_owned(),
            edge,
            row,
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

/// A file's IMPORTS entries from its import tables, as
/// `_defer_module_import_edges` and the missing patterns queue them: each
/// binding of the import map in its order, at its site; then each import
/// that binds no local name, at its; then each target the CommonJS
/// destructuring fallback defers, at none.
pub fn pending_imports(imports: &Imports) -> Vec<PendingImport> {
    let sites: HashMap<&str, &ImportSite> = imports
        .sites
        .iter()
        .map(|(local, site)| (local.as_str(), site))
        .collect();
    let mut pending: Vec<PendingImport> = imports
        .mapping
        .iter()
        .map(|(local, full_name)| PendingImport {
            full_name: full_name.clone(),
            site: sites.get(local.as_str()).map(|site| (*site).clone()),
        })
        .collect();
    pending.extend(imports.unbound.iter().map(|(target, site)| PendingImport {
        full_name: target.clone(),
        site: Some(site.clone()),
    }));
    pending.extend(imports.missing.iter().map(|target| PendingImport {
        full_name: target.clone(),
        site: None,
    }));
    pending
}
