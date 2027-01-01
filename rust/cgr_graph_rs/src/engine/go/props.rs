//! The properties pass 2 writes on each Go definition's node, computed
//! where the engine reads the file (docs/reports/PHASE3_GO.md, section 3,
//! stage 4), for the rows a later step writes in Python's place. Each is a
//! port of the Python that writes it, rule for rule:
//!
//! - a function's (`_build_function_props` in
//!   `codebase_rag/parsers/function_ingest.py`): its name, modifiers and
//!   decorators, start, name token, end, docstring, whether it is exported,
//!   positional parameters, return and parameter types, first and chained
//!   results, AST fingerprints and anchor hash;
//! - a method's, from a receiver or an interface's method spec
//!   (`ingest_method` in `codebase_rag/parsers/utils.py`, called without the
//!   queries, so with no modifiers or decorators): the same less the first
//!   result;
//! - a type's (`_process_class_node` in
//!   `codebase_rag/parsers/class_ingest/mixin.py`): its name, modifiers,
//!   start, end, docstring, whether it is exported, an interface's embeds, a
//!   struct's field types, and its anchor hash;
//! - a module's documentation (`_ingest_module_node`), with its name and
//!   package clause.
//!
//! The modifiers are what Go's highlights query captures as `@keyword` in a
//! definition's header (`extract_modifiers_and_decorators`), read with the
//! query text of the grammar compiled into the crate: the file the Python
//! package's `HIGHLIGHTS_QUERY` reads at the same release
//! (`test_grammar_pins.py` holds them equal), which the parser loader also
//! hands py-tree-sitter for Go. The fingerprints and anchor hash are the
//! tree walks' (`crate::trees`), with the rules Python hands them.
//!
//! `codebase_rag/tests/test_go_engine_definition_props.py` holds every value
//! to the one Python writes, on every Go snippet the tests write.

use std::sync::OnceLock;

use tree_sitter::{Node, Query, QueryCursor, StreamingIterator};

use super::docs;
use super::extract::{
    chain_return, field_types, first_result, named_children, signature, text, Site,
};
use super::facts::{DeclaredConstant, Groups, Lists, Members};
use super::syntax::{
    FIELD_BODY, FIELD_NAME, FIELD_PARAMETERS, FIELD_RESULT, PARAMETER_DECLARATION, PARAMETER_LIST,
    VARIADIC_PARAMETER_DECLARATION,
};
use super::{language, GO_LANGUAGE};
use crate::engine::ignore::python_str::{split, strip};
use crate::engine::merge::Label;
use crate::grammars;
use crate::trees::{anchor_hash, ast_fingerprint, Rules, Source};

#[cfg(test)]
mod tests;

/// The label a module's node carries (`cs.NodeLabel.MODULE`).
pub const MODULE: &str = "Module";

// The properties' keys, each `codebase_rag/constants`' `KEY_*` of its name
// (`NAMES`).
pub const QUALIFIED_NAME: &str = "qualified_name";
pub const NAME: &str = "name";
pub const MODIFIERS: &str = "modifiers";
pub const DECORATORS: &str = "decorators";
pub const START_LINE: &str = "start_line";
pub const START_COL: &str = "start_col";
pub const NAME_START_LINE: &str = "name_start_line";
pub const NAME_START_COL: &str = "name_start_col";
pub const END_LINE: &str = "end_line";
pub const DOCSTRING: &str = "docstring";
pub const IS_EXPORTED: &str = "is_exported";
pub const POSITIONAL_PARAMS: &str = "positional_params";
pub const RETURN_TYPE: &str = "return_type";
pub const PARAM_TYPES: &str = "param_types";
pub const FIRST_RETURN_TYPE: &str = "first_return_type";
pub const CHAIN_RETURN_TYPE: &str = "chain_return_type";
pub const AST_FINGERPRINT: &str = "ast_fingerprint";
pub const AST_FINGERPRINT_NODES: &str = "ast_fingerprint_nodes";
pub const AST_BRANCH_FINGERPRINTS: &str = "ast_branch_fingerprints";
pub const ANCHOR_HASH: &str = "anchor_hash";
pub const BASE_TYPES: &str = "base_types";
pub const EMBEDS: &str = "embeds";
pub const FIELD_TYPES: &str = "field_types";
pub const GO_PACKAGE: &str = "go_package";

/// Between the parts of a path from the root.
const PATH_SEPARATOR: char = '/';
/// A variadic parameter's place (`cs.POSITIONAL_REST_PREFIX`).
const REST_PREFIX: &str = "...";
/// A parameter declared by its type alone (`cs.CHAR_UNDERSCORE`).
const UNNAMED: &str = "_";
/// Between a struct field's name and its type (`cs.FIELD_TYPE_SEPARATOR`).
const FIELD_TYPE_SEPARATOR: &str = "\t";
/// The capture names a definition's modifiers and decorators come from
/// (`_collect_modifier_captures`): `@keyword` itself, any
/// `@keyword.modifier...`, and any `@attribute...` or
/// `@function.decorator...`.
const CAPTURE_KEYWORD: &str = "keyword";
const CAPTURE_KEYWORD_MODIFIER: &str = "keyword.modifier";
const CAPTURE_ATTRIBUTE: &str = "attribute";
const CAPTURE_FUNCTION_DECORATOR: &str = "function.decorator";
/// The keywords that are never a modifier (`cs.EXCLUDED_KEYWORDS`).
pub const EXCLUDED_KEYWORDS: [&str; 22] = [
    "def",
    "class",
    "fn",
    "struct",
    "impl",
    "interface",
    "enum",
    "function",
    "trait",
    "type",
    "void",
    "None",
    "True",
    "False",
    "null",
    "true",
    "false",
    "return",
    "import",
    "from",
    "as",
    "where",
];

/// The graph's names the rows carry, each as `(name in codebase_rag/
/// constants, value)`, which the Python suite holds to the constants.
pub const NAMES: &[(&str, &str)] = &[
    ("MODULE", MODULE),
    ("KEY_QUALIFIED_NAME", QUALIFIED_NAME),
    ("KEY_NAME", NAME),
    ("KEY_MODIFIERS", MODIFIERS),
    ("KEY_DECORATORS", DECORATORS),
    ("KEY_START_LINE", START_LINE),
    ("KEY_START_COL", START_COL),
    ("KEY_NAME_START_LINE", NAME_START_LINE),
    ("KEY_NAME_START_COL", NAME_START_COL),
    ("KEY_END_LINE", END_LINE),
    ("KEY_DOCSTRING", DOCSTRING),
    ("KEY_IS_EXPORTED", IS_EXPORTED),
    ("KEY_POSITIONAL_PARAMS", POSITIONAL_PARAMS),
    ("KEY_RETURN_TYPE", RETURN_TYPE),
    ("KEY_PARAM_TYPES", PARAM_TYPES),
    ("KEY_FIRST_RETURN_TYPE", FIRST_RETURN_TYPE),
    ("KEY_CHAIN_RETURN_TYPE", CHAIN_RETURN_TYPE),
    ("KEY_AST_FINGERPRINT", AST_FINGERPRINT),
    ("KEY_AST_FINGERPRINT_NODES", AST_FINGERPRINT_NODES),
    ("KEY_AST_BRANCH_FINGERPRINTS", AST_BRANCH_FINGERPRINTS),
    ("KEY_ANCHOR_HASH", ANCHOR_HASH),
    ("KEY_EMBEDS", EMBEDS),
    ("KEY_BASE_TYPES", BASE_TYPES),
    ("KEY_FIELD_TYPES", FIELD_TYPES),
    ("KEY_GO_PACKAGE", GO_PACKAGE),
    ("POSITIONAL_REST_PREFIX", REST_PREFIX),
    ("CHAR_UNDERSCORE", UNNAMED),
    ("FIELD_TYPE_SEPARATOR", FIELD_TYPE_SEPARATOR),
    ("CAPTURE_KEYWORD", CAPTURE_KEYWORD),
    ("CAPTURE_KEYWORD_MODIFIER", CAPTURE_KEYWORD_MODIFIER),
    ("CAPTURE_ATTRIBUTE", CAPTURE_ATTRIBUTE),
    ("CAPTURE_FUNCTION_DECORATOR", CAPTURE_FUNCTION_DECORATOR),
];

/// A property's value as Python's dict holds it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Value {
    Text(String),
    Number(usize),
    Bool(bool),
    Null,
    List(Vec<String>),
}

/// A node's properties, in the order Python adds them.
pub type Properties = Vec<(&'static str, Value)>;

/// A definition's properties before the fold names it: all but its
/// qualified name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DefinitionProps {
    pub label: Label,
    pub properties: Properties,
}

/// What reading a file's properties adds to its summary: its module's
/// documentation and each definition's properties, by the definition's
/// place in the file's list; each definition declared inside a function or
/// a method, by its place, with that declaration, for the edge that
/// contains it (`rows`); each definition's members, by its place, and each
/// receiver method's, by its place among the receivers (`facts`); and each
/// import as `(local name, the module it maps to, its spec's site)`, in the
/// order written, the targets filled once the engine has mapped the paths
/// (`Engine::go_index_members`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FileProps {
    pub constants: Vec<DeclaredConstant>,
    pub docstring: Option<String>,
    pub definitions: Vec<(usize, DefinitionProps)>,
    pub enclosed: Vec<(usize, Enclosing)>,
    pub members: Vec<(usize, Members)>,
    pub receivers: Vec<(usize, Members)>,
    pub imports: Vec<(String, String, Site)>,
}

impl FileProps {
    /// Keep a definition's members, when it has any.
    pub fn add_members(&mut self, at: usize, members: Members) {
        if !members.is_empty() {
            self.members.push((at, members));
        }
    }
}

/// The function or method a definition is declared in, as
/// `_determine_function_parent` climbs to it: the first declaration with a
/// body or without one above the definition, short of the file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Enclosing {
    /// A method with a name and a receiver type, by where it starts: the
    /// method stage 6 places there, which the deferred link reads back by
    /// that position (`_enclosing_function_parent`'s Go branch).
    Receiver(usize, usize),
    /// Any other declaration, by the name Python rebuilds for it
    /// (`_resolve_function_identity`): the scope parts between its module
    /// and it, and its own name.
    Declaration { scope: Vec<String>, name: String },
}

/// One node's row: its label, its qualified name and its properties, the
/// qualified name first among them, as Python's dict holds it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NodeRow {
    pub label: &'static str,
    pub qualified_name: String,
    pub properties: Properties,
}

impl NodeRow {
    pub fn new(label: &'static str, qualified_name: &str, properties: Properties) -> NodeRow {
        let mut named = Vec::with_capacity(properties.len() + 1);
        named.push((QUALIFIED_NAME, Value::Text(qualified_name.to_owned())));
        named.extend(properties);
        NodeRow {
            label,
            qualified_name: qualified_name.to_owned(),
            properties: named,
        }
    }
}

/// The Module row of a file (`_ingest_module_node`): its file's name, its
/// documentation when it has some, and its package clause when it names
/// one. Its path, absolute path and flow and generator marks are the
/// file's, which Python writes.
pub fn module_row(
    module_qn: &str,
    path: &str,
    docstring: Option<String>,
    package: Option<&str>,
) -> NodeRow {
    let file_name = path.rsplit(PATH_SEPARATOR).next().unwrap_or(path);
    let mut properties: Properties = vec![(NAME, Value::Text(file_name.to_owned()))];
    if let Some(docstring) = docstring {
        properties.push((DOCSTRING, Value::Text(docstring)));
    }
    if let Some(package) = package {
        properties.push((GO_PACKAGE, Value::Text(package.to_owned())));
    }
    NodeRow::new(MODULE, module_qn, properties)
}

/// Go's highlights query as the grammar compiled in carries it; None if
/// it does not compile, where Python's query is None too and every
/// definition has no modifiers.
fn highlights() -> Option<&'static Query> {
    static HIGHLIGHTS: OnceLock<Option<Query>> = OnceLock::new();
    HIGHLIGHTS
        .get_or_init(|| {
            let source = grammars::grammar(GO_LANGUAGE)?.highlights;
            Query::new(&language(), source).ok()
        })
        .as_ref()
}

/// `extract_modifiers_and_decorators` with Go's query; nothing where it does
/// not compile.
fn modifiers_and_decorators(
    node: Node<'_>,
    header_end: usize,
    source: &[u8],
) -> (Vec<String>, Vec<String>) {
    highlights().map_or_else(Default::default, |query| {
        captured_modifiers(query, node, header_end, source)
    })
}

/// `extract_modifiers_and_decorators`: a highlights query's captures over
/// `node` from its start to `header_end`, each capture name's nodes in source
/// order, the names in the order the cursor first yields them (Python's
/// dict), each text taken once.
pub(crate) fn captured_modifiers(
    query: &Query,
    node: Node<'_>,
    header_end: usize,
    source: &[u8],
) -> (Vec<String>, Vec<String>) {
    let mut modifiers = Vec::new();
    let mut decorators = Vec::new();
    let mut cursor = QueryCursor::new();
    cursor.set_byte_range(node.start_byte()..header_end);
    let mut captured: Vec<(u32, Vec<Node<'_>>)> = Vec::new();
    let mut captures = cursor.captures(query, node, source);
    while let Some((found, at)) = captures.next() {
        let capture = found.captures()[*at];
        match captured
            .iter_mut()
            .find(|(index, _)| *index == capture.index)
        {
            Some((_, nodes)) => nodes.push(capture.node),
            None => captured.push((capture.index, vec![capture.node])),
        }
    }
    let names = query.capture_names();
    for (index, mut nodes) in captured {
        nodes.sort_by_key(|node| (node.start_byte(), node.end_byte()));
        let name = names[index as usize];
        if name.starts_with(CAPTURE_KEYWORD_MODIFIER) || name == CAPTURE_KEYWORD {
            append_unique(&nodes, source, &mut modifiers, &EXCLUDED_KEYWORDS);
        } else if name.starts_with(CAPTURE_ATTRIBUTE)
            || name.starts_with(CAPTURE_FUNCTION_DECORATOR)
        {
            append_unique(&nodes, source, &mut decorators, &[]);
        }
    }
    (modifiers, decorators)
}

/// `_append_unique_texts`.
fn append_unique(nodes: &[Node<'_>], source: &[u8], out: &mut Vec<String>, excluded: &[&str]) {
    for node in nodes {
        let text = text(*node, source);
        if !text.is_empty() && !out.contains(&text) && !excluded.contains(&text.as_str()) {
            out.push(text);
        }
    }
}

/// Go exports a name that starts with an upper-case letter
/// (`_go_exported`, Python's `str.isupper` on its first character).
fn is_exported(name: &str) -> bool {
    name.chars().next().is_some_and(char::is_uppercase)
}

/// A node's start or end row from 1.
pub(crate) fn line(row: usize) -> Value {
    Value::Number(row + 1)
}

/// `_name_start_point` and `_member_name_start_point`: where the `name`
/// field starts, else the node.
pub(crate) fn name_start(node: Node<'_>) -> (usize, usize) {
    let anchor = node.child_by_field_name(FIELD_NAME).unwrap_or(node);
    let point = anchor.start_position();
    (point.row + 1, point.column)
}

/// Whether `kind` holds `marker`, as Python's `in` on a type name.
fn holds(kind: &str, marker: &[u8]) -> bool {
    marker.is_empty()
        || kind
            .as_bytes()
            .windows(marker.len())
            .any(|part| part == marker)
}

/// `declared_positional_params(node, GO)`: one slot per declared name, `_`
/// for a type alone, `...name` for the variadic one; None without a
/// parameter list, or with a child it cannot count (an `ERROR`) or a name
/// with no text.
fn positional_params(node: Node<'_>, source: &[u8], rules: &Rules) -> Option<Vec<String>> {
    let params = node
        .child_by_field_name(FIELD_PARAMETERS)
        .filter(|params| params.kind() == PARAMETER_LIST)?;
    let mut entries = Vec::new();
    for declaration in named_children(params) {
        // A comment holds no slot (`_named`).
        if holds(declaration.kind(), &rules.comment) {
            continue;
        }
        let mut cursor = declaration.walk();
        let names = declaration
            .children_by_field_name(FIELD_NAME, &mut cursor)
            .map(|name| spelling(name, source))
            .collect::<Option<Vec<String>>>()?;
        match declaration.kind() {
            PARAMETER_DECLARATION if names.is_empty() => entries.push(UNNAMED.to_owned()),
            PARAMETER_DECLARATION => entries.extend(names),
            VARIADIC_PARAMETER_DECLARATION => {
                let name = names.into_iter().next();
                entries.push(format!(
                    "{REST_PREFIX}{}",
                    name.as_deref().unwrap_or(UNNAMED)
                ));
            }
            _ => return None,
        }
    }
    Some(entries)
}

/// `_source`: a name's text with its runs of space made one, None for none.
fn spelling(node: Node<'_>, source: &[u8]) -> Option<String> {
    let text = text(node, source);
    (!text.is_empty()).then(|| split(&text).collect::<Vec<_>>().join(" "))
}

/// `type_facts_props(extract_type_facts(node, GO))`: the result as written,
/// when there is one, and one parameter type per declared name, when there
/// is a parameter list.
fn type_facts(node: Node<'_>, source: &[u8], properties: &mut Properties) {
    let result = node
        .child_by_field_name(FIELD_RESULT)
        .map(|result| strip(&text(result, source)).to_owned())
        .unwrap_or_default();
    if !result.is_empty() {
        properties.push((RETURN_TYPE, Value::Text(result)));
    }
    if node.child_by_field_name(FIELD_PARAMETERS).is_some() {
        properties.push((PARAM_TYPES, Value::List(signature(node, source).params)));
    }
}

/// `fingerprint_props`: the skeleton's digests, for a definition with a
/// body.
pub(crate) fn fingerprint(node: Node<'_>, rules: &Rules, properties: &mut Properties) {
    if let Some(found) = ast_fingerprint(node, rules) {
        properties.push((AST_FINGERPRINT, Value::Text(found.fingerprint)));
        properties.push((
            AST_FINGERPRINT_NODES,
            Value::Number(found.node_count as usize),
        ));
        properties.push((
            AST_BRANCH_FINGERPRINTS,
            Value::List(found.branch_fingerprints),
        ));
    }
}

/// `anchor_hash_props`.
pub(crate) fn anchor(
    node: Node<'_>,
    decorators: &[String],
    source: &[u8],
    rules: &Rules,
) -> (&'static str, Value) {
    let source = Source {
        bytes: Some(source),
    };
    (
        ANCHOR_HASH,
        Value::Text(anchor_hash(node, decorators, source, rules)),
    )
}

/// What reading one file's properties keeps across its definitions: the tree
/// walks' rules, the siblings each doc comment is looked for among, the
/// type parameter lists each annotation's ancestors hold, and the capture
/// groups that ask for parameters and fields.
pub struct Reader<'r, 't> {
    pub rules: &'r Rules,
    pub siblings: docs::SiblingIndex<'t>,
    pub lists: Lists<'t>,
    pub groups: Groups,
}

impl<'r> Reader<'r, '_> {
    pub fn new(rules: &'r Rules) -> Self {
        Self::with_groups(rules, Groups::default())
    }

    pub fn with_groups(rules: &'r Rules, groups: Groups) -> Self {
        Reader {
            rules,
            siblings: docs::SiblingIndex::default(),
            lists: Lists::default(),
            groups,
        }
    }
}

/// The properties a function and a method share, up to `is_exported`.
fn callable_head<'t>(
    node: Node<'t>,
    name: &str,
    (modifiers, decorators): (Vec<String>, Vec<String>),
    source: &[u8],
    siblings: &docs::SiblingIndex<'t>,
) -> Properties {
    let start = node.start_position();
    let (name_line, name_column) = name_start(node);
    vec![
        (NAME, Value::Text(name.to_owned())),
        (MODIFIERS, Value::List(modifiers)),
        (DECORATORS, Value::List(decorators)),
        (START_LINE, line(start.row)),
        (START_COL, Value::Number(start.column)),
        (NAME_START_LINE, Value::Number(name_line)),
        (NAME_START_COL, Value::Number(name_column)),
        (END_LINE, line(node.end_position().row)),
        (
            DOCSTRING,
            docs::definition_docstring(node, source, siblings).map_or(Value::Null, Value::Text),
        ),
        (IS_EXPORTED, Value::Bool(is_exported(name))),
    ]
}

/// A free function's properties (`_build_function_props`); `name` is the
/// one it registers under.
pub fn function<'t>(
    node: Node<'t>,
    name: &str,
    source: &[u8],
    reader: &Reader<'_, 't>,
) -> DefinitionProps {
    let rules = reader.rules;
    let header_end = node
        .child_by_field_name(FIELD_BODY)
        .map_or(node.end_byte(), |body| body.start_byte());
    let (modifiers, decorators) = modifiers_and_decorators(node, header_end, source);
    let mut properties = callable_head(
        node,
        name,
        (modifiers, decorators.clone()),
        source,
        &reader.siblings,
    );
    if let Some(params) = positional_params(node, source, rules) {
        properties.push((POSITIONAL_PARAMS, Value::List(params)));
    }
    type_facts(node, source, &mut properties);
    if let Some(first) = first_result(node, source).filter(|first| !first.is_empty()) {
        properties.push((FIRST_RETURN_TYPE, Value::Text(first)));
    }
    if let Some(chain) = chain_return(node, source).filter(|chain| !chain.is_empty()) {
        properties.push((CHAIN_RETURN_TYPE, Value::Text(chain)));
    }
    fingerprint(node, rules, &mut properties);
    properties.push(anchor(node, &decorators, source, rules));
    DefinitionProps {
        label: Label::Function,
        properties,
    }
}

/// A method's properties (`ingest_method` without the queries), for a
/// receiver's `method_declaration` and an interface's `method_elem`.
pub fn method<'t>(
    node: Node<'t>,
    name: &str,
    source: &[u8],
    reader: &Reader<'_, 't>,
) -> Properties {
    let rules = reader.rules;
    let mut properties = callable_head(
        node,
        name,
        (Vec::new(), Vec::new()),
        source,
        &reader.siblings,
    );
    if let Some(params) = positional_params(node, source, rules) {
        properties.push((POSITIONAL_PARAMS, Value::List(params)));
    }
    type_facts(node, source, &mut properties);
    if let Some(chain) = chain_return(node, source).filter(|chain| !chain.is_empty()) {
        properties.push((CHAIN_RETURN_TYPE, Value::Text(chain)));
    }
    fingerprint(node, rules, &mut properties);
    properties.push(anchor(node, &[], source, rules));
    properties
}

/// A type's properties (`_process_class_node`): `embeds` are an
/// interface's, as written, and the struct's fields are read from the
/// type's own struct child, whatever its label (`build_field_type_map`).
pub fn type_declaration<'t>(
    node: Node<'t>,
    name: &str,
    label: Label,
    embeds: Option<&[String]>,
    source: &[u8],
    reader: &Reader<'_, 't>,
) -> DefinitionProps {
    let rules = reader.rules;
    let (modifiers, decorators) = modifiers_and_decorators(node, node.end_byte(), source);
    let start = node.start_position();
    let mut properties = vec![
        (NAME, Value::Text(name.to_owned())),
        (MODIFIERS, Value::List(modifiers)),
        (DECORATORS, Value::List(decorators.clone())),
        (START_LINE, line(start.row)),
        (START_COL, Value::Number(start.column)),
        (END_LINE, line(node.end_position().row)),
        (
            DOCSTRING,
            docs::definition_docstring(node, source, &reader.siblings)
                .map_or(Value::Null, Value::Text),
        ),
        (IS_EXPORTED, Value::Bool(is_exported(name))),
    ];
    if let Some(embeds) = embeds {
        properties.push((EMBEDS, Value::List(embeds.to_vec())));
    }
    // A type's hash covers its whole subtree; only callables are
    // fingerprinted.
    properties.push(anchor(node, &decorators, source, rules));
    let structure = field_types(node, source);
    if !structure.embeds.is_empty() {
        properties.push((BASE_TYPES, Value::List(structure.embeds)));
    }
    let mut fields = structure.fields;
    if !fields.is_empty() {
        fields.sort_by(|a, b| a.0.cmp(&b.0));
        let entries = fields
            .into_iter()
            .map(|(field, type_name)| format!("{field}{FIELD_TYPE_SEPARATOR}{type_name}"))
            .collect();
        properties.push((FIELD_TYPES, Value::List(entries)));
    }
    DefinitionProps { label, properties }
}
