//! The properties pass 2 writes on each JS/TS definition's node, computed
//! where the engine reads the file (docs/reports/PHASE4_JSTS.md, section 3,
//! stage 4). Each is a port of the Python that writes it, rule for rule:
//!
//! - a function's (`_build_function_props` in
//!   `codebase_rag/parsers/function_ingest.py`, then
//!   `_mark_js_ts_name_scope`): its name, modifiers and decorators, start,
//!   name token, end, docstring, whether it is exported, positional
//!   parameters, return and parameter types, AST fingerprints, anchor hash,
//!   decorated start, and an object member's and a body-scoped name's marks;
//! - a method's (`ingest_method` in `codebase_rag/parsers/utils.py`): the
//!   same less the marks, with a getter's `is_property`;
//! - a class's, interface's, enum's, type alias's and namespace's
//!   (`_process_class_node` in `codebase_rag/parsers/class_ingest/mixin.py`):
//!   its name, modifiers, decorators, start, end, docstring, whether it is
//!   exported, anchor hash and decorated start;
//! - a module's name, documentation and interface fingerprint
//!   (`_ingest_module_node`).
//!
//! The modifiers and decorators are what the highlights query captures in a
//! definition's header (`extract_modifiers_and_decorators`): the query text
//! of the grammar compiled into the crate, the file its Python package's
//! `HIGHLIGHTS_QUERY` reads at the same release, followed by cgr's own
//! `queries/highlights/javascript.scm` or `typescript.scm` (TSX reads
//! TypeScript's), as `parser_loader._highlights_source` joins them;
//! `codebase_rag/tests/test_js_ts_engine_definition_props.py` holds the two
//! texts equal. The fingerprints and anchor hash are the tree walks'
//! (`crate::trees`), with the rules Python hands them.

use std::sync::OnceLock;

use tree_sitter::{Node, Query, QueryCursor, StreamingIterator};

use super::ancestry::Ancestry;
use super::docs::{self, SiblingIndex};
use super::exports::Exports;
use super::syntax as sx;
use super::Grammar;
use crate::engine::go::extract::{children, named_children, text};
use crate::engine::go::props::{
    Properties, Value, ANCHOR_HASH, AST_BRANCH_FINGERPRINTS, AST_FINGERPRINT,
    AST_FINGERPRINT_NODES, DECORATORS, DOCSTRING, END_LINE, EXCLUDED_KEYWORDS, IS_EXPORTED,
    MODIFIERS, NAME, NAME_START_COL, NAME_START_LINE, PARAM_TYPES, POSITIONAL_PARAMS, RETURN_TYPE,
    START_COL, START_LINE,
};
use crate::engine::ignore::python_str::{split, strip};
use crate::trees::{anchor_hash, ast_fingerprint, Rules, Source};

// The keys only JS/TS writes, each `codebase_rag/constants`' `KEY_*` of its
// name (`NAMES`).
pub const DECORATED_START_LINE: &str = "decorated_start_line";
pub const INTERFACE_FINGERPRINT: &str = "interface_fingerprint";
pub const IS_OBJECT_MEMBER: &str = "is_object_member";
pub const OBJECT_BINDING: &str = "object_binding";
pub const IS_BODY_SCOPED_NAME: &str = "is_body_scoped_name";
pub const IS_PROPERTY: &str = "is_property";

/// cgr's own `queries/highlights/javascript.scm`, which the parser loader
/// appends to the grammar's query: plain-JS modifier tokens only, as one
/// TypeScript-only token would fail the whole query.
pub const JAVASCRIPT_HIGHLIGHTS: &str = r#"; Plain-JS modifier tokens only: public/private/protected/readonly/abstract/
; declare/override are TypeScript-only node kinds, and one invalid token makes
; the WHOLE concatenated highlights query fail to compile, silently zeroing
; modifiers and decorators for the language (issue #525).
(decorator) @function.decorator

[
  "async"
  "export"
  "default"
  "static"
  "get"
  "set"
] @keyword.modifier
"#;

/// cgr's own `queries/highlights/typescript.scm`, which TSX reads too.
pub const TYPESCRIPT_HIGHLIGHTS: &str = r#"(decorator) @function.decorator

[
  "async"
  "export"
  "default"
  "static"
  "get"
  "set"
  "public"
  "private"
  "protected"
  "readonly"
  "abstract"
  "declare"
  "override"
] @keyword.modifier
"#;

/// The graph's names the rows carry beyond Go's (`go::props::NAMES`), each
/// as `(name in codebase_rag/constants, value)`, which the Python suite
/// holds to the constants.
pub const NAMES: &[(&str, &str)] = &[
    ("KEY_DECORATED_START_LINE", DECORATED_START_LINE),
    ("KEY_INTERFACE_FINGERPRINT", INTERFACE_FINGERPRINT),
    ("KEY_IS_OBJECT_MEMBER", IS_OBJECT_MEMBER),
    ("KEY_OBJECT_BINDING", OBJECT_BINDING),
    ("KEY_IS_BODY_SCOPED_NAME", IS_BODY_SCOPED_NAME),
    ("KEY_IS_PROPERTY", IS_PROPERTY),
    ("POSITIONAL_OPTIONAL_SUFFIX", OPTIONAL_SUFFIX),
    ("POSITIONAL_REST_PREFIX", REST_PREFIX),
];

/// The capture names a definition's modifiers and decorators come from
/// (`_collect_modifier_captures`).
const CAPTURE_KEYWORD: &str = "keyword";
const CAPTURE_KEYWORD_MODIFIER: &str = "keyword.modifier";
const CAPTURE_ATTRIBUTE: &str = "attribute";
const CAPTURE_FUNCTION_DECORATOR: &str = "function.decorator";
/// A parameter a call may leave out (`cs.POSITIONAL_OPTIONAL_SUFFIX`).
const OPTIONAL_SUFFIX: &str = "?";
/// A rest parameter's place (`cs.POSITIONAL_REST_PREFIX`).
const REST_PREFIX: &str = "...";
/// What a type annotation opens with (`cs.CHAR_COLON`).
const COLON: char = ':';
/// A node kind holding it is a comment (`cs.AST_FP_COMMENT_SUBSTRING`).
const COMMENT_SUBSTRING: &str = "comment";
/// Between the parts of a path from the root.
const PATH_SEPARATOR: char = '/';
/// The parents a definition's modifiers are read on instead of it
/// (`_annotated_nodes`): `export`, and Dart's `method_signature`, which
/// TypeScript spells a node kind too.
const ANNOTATED_PARENTS: [&str; 2] = [sx::EXPORT_STATEMENT, sx::METHOD_SIGNATURE];
/// The kinds whose parameter list a call cannot be judged by
/// (`_JS_TS_SIGNATURES`).
const SIGNATURES: [&str; 3] = [
    sx::FUNCTION_SIGNATURE,
    sx::METHOD_SIGNATURE,
    sx::ABSTRACT_METHOD_SIGNATURE,
];
/// The parameters a type annotation and a pattern wrap
/// (`_JS_TS_WRAPPED`, `_TS_TYPED`).
pub(super) const WRAPPED_PARAMETERS: [&str; 2] = [sx::REQUIRED_PARAMETER, sx::OPTIONAL_PARAMETER];

/// The full highlights query text Python compiles for `grammar`
/// (`_highlights_source`).
pub fn highlights_text(grammar: Grammar) -> String {
    let (package, own) = match grammar {
        Grammar::JavaScript => (
            tree_sitter_javascript::HIGHLIGHT_QUERY,
            JAVASCRIPT_HIGHLIGHTS,
        ),
        Grammar::TypeScript | Grammar::Tsx => (
            tree_sitter_typescript::HIGHLIGHTS_QUERY,
            TYPESCRIPT_HIGHLIGHTS,
        ),
    };
    if package.is_empty() {
        own.to_owned()
    } else {
        format!("{package}\n{own}")
    }
}

/// Each grammar's highlights query, compiled once; None where it does not
/// compile, as Python's is None then and every definition has no modifiers.
fn highlights(grammar: Grammar) -> Option<&'static Query> {
    static QUERIES: [OnceLock<Option<Query>>; 3] =
        [OnceLock::new(), OnceLock::new(), OnceLock::new()];
    let slot = Grammar::ALL
        .iter()
        .position(|each| *each == grammar)
        .unwrap_or_default();
    QUERIES[slot]
        .get_or_init(|| Query::new(&grammar.language(), &highlights_text(grammar)).ok())
        .as_ref()
}

/// What reading one file's properties keeps across its definitions.
pub struct Reader<'r, 't> {
    pub grammar: Grammar,
    pub source: &'t [u8],
    pub rules: &'r Rules,
    pub siblings: SiblingIndex<'t>,
    pub exports: Exports<'t>,
    /// Each node's parent, which the walks out to the module step through.
    pub ancestry: Ancestry<'t>,
}

/// A node's start or end row from 1.
fn line(row: usize) -> Value {
    Value::Number(row + 1)
}

/// `_name_start_point` and `_member_name_start_point`: where the `name`
/// field starts, else the node.
fn name_start(node: Node<'_>) -> (usize, usize) {
    let anchor = node.child_by_field_name(sx::FIELD_NAME).unwrap_or(node);
    let point = anchor.start_position();
    (point.row + 1, point.column)
}

/// `_annotated_nodes`: the nodes a definition's modifiers are written on,
/// in source order: a method's decorators above it, then it, or the
/// `export` around it.
fn annotated_nodes(node: Node<'_>) -> Vec<Node<'_>> {
    let target = node
        .parent()
        .filter(|parent| ANNOTATED_PARENTS.contains(&parent.kind()))
        .unwrap_or(node);
    let mut nodes = vec![target];
    if target.kind() == sx::METHOD_DEFINITION {
        let mut sibling = target.prev_named_sibling();
        while let Some(decorator) = sibling.filter(|sibling| sibling.kind() == sx::DECORATOR) {
            nodes.insert(0, decorator);
            sibling = decorator.prev_named_sibling();
        }
    }
    nodes
}

/// `extract_modifiers_and_decorators`: the query's captures over each
/// annotated node, the definition's own up to its body, each capture
/// name's nodes in source order, the names in the order the cursor first
/// yields them (Python's dict), each text taken once.
fn modifiers_and_decorators(node: Node<'_>, reader: &Reader<'_, '_>) -> (Vec<String>, Vec<String>) {
    let mut modifiers = Vec::new();
    let mut decorators = Vec::new();
    let Some(query) = highlights(reader.grammar) else {
        return (modifiers, decorators);
    };
    let header_end = node
        .child_by_field_name(sx::FIELD_BODY)
        .map_or(node.end_byte(), |body| body.start_byte());
    let nodes = annotated_nodes(node);
    let target = nodes[nodes.len() - 1];
    for annotated in nodes {
        let end = if annotated.id() == target.id() {
            header_end
        } else {
            annotated.end_byte()
        };
        let mut cursor = QueryCursor::new();
        cursor.set_byte_range(annotated.start_byte()..end);
        let mut captured: Vec<(u32, Vec<Node<'_>>)> = Vec::new();
        let mut captures = cursor.captures(query, annotated, reader.source);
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
                append_unique(&nodes, reader.source, &mut modifiers, &EXCLUDED_KEYWORDS);
            } else if name.starts_with(CAPTURE_ATTRIBUTE)
                || name.starts_with(CAPTURE_FUNCTION_DECORATOR)
            {
                append_unique(&nodes, reader.source, &mut decorators, &[]);
            }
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

/// `decorated_start_props`: the first annotated node's line, when it is
/// above the definition's own.
fn decorated_start(node: Node<'_>, properties: &mut Properties) {
    let first = annotated_nodes(node)[0].start_position().row;
    if first < node.start_position().row {
        properties.push((DECORATED_START_LINE, line(first)));
    }
}

/// The unwrapped declaration and key of an overload's statement, as
/// `codebase_rag/parsers/js_ts/overloads.py` reads them.
pub mod overloads {
    use std::collections::HashSet;

    use tree_sitter::Node;

    use super::super::syntax as sx;
    use crate::engine::go::extract::{children, named_children, text};

    /// Each wraps one declaration (`_WRAPPERS`).
    const WRAPPERS: [&str; 2] = [sx::EXPORT_STATEMENT, sx::AMBIENT_DECLARATION];
    /// Implementations a signature folds into (`_IMPLEMENTATIONS`).
    const IMPLEMENTATIONS: [&str; 2] =
        [sx::FUNCTION_DECLARATION, sx::GENERATOR_FUNCTION_DECLARATION];
    /// What may stand between two overloads (`_BETWEEN_OVERLOADS`).
    const BETWEEN: [&str; 2] = [sx::COMMENT, sx::DECORATOR];

    /// `_Key`: a declaration's name and whether it is `static`.
    pub type Key = (Option<String>, bool);

    /// `_key`.
    pub fn key(declaration: Node<'_>, source: &[u8]) -> Key {
        (
            declaration
                .child_by_field_name(sx::FIELD_NAME)
                .map(|name| text(name, source)),
            children(declaration)
                .iter()
                .any(|child| child.kind() == sx::STATIC),
        )
    }

    /// `_statement_of`: the statement a declaration is written as.
    fn statement_of(declaration: Node<'_>) -> Node<'_> {
        let mut declaration = declaration;
        while let Some(parent) = declaration
            .parent()
            .filter(|parent| WRAPPERS.contains(&parent.kind()))
        {
            declaration = parent;
        }
        declaration
    }

    /// `_unwrapped`: the declaration inside the statement's wrappers.
    fn unwrapped(statement: Node<'_>) -> Node<'_> {
        let mut statement = statement;
        while WRAPPERS.contains(&statement.kind()) {
            let Some(inner) = named_children(statement)
                .into_iter()
                .find(|child| !BETWEEN.contains(&child.kind()))
            else {
                break;
            };
            statement = inner;
        }
        statement
    }

    /// `folded_overload_signatures`: the start bytes of the signatures that
    /// fold into another declaration of their function, block by block.
    pub fn folded<'t>(functions: &[Node<'t>], source: &[u8]) -> HashSet<usize> {
        // The blocks in the order first met, each once: a scan of those
        // already met per signature costs a declaration file of many
        // namespaces the square of their number.
        let mut blocks: Vec<Node<'t>> = Vec::new();
        let mut seen_blocks: HashSet<usize> = HashSet::new();
        for node in functions {
            if node.kind() != sx::FUNCTION_SIGNATURE {
                continue;
            }
            if let Some(block) = statement_of(*node).parent() {
                if seen_blocks.insert(block.id()) {
                    blocks.push(block);
                }
            }
        }
        let mut folded = HashSet::new();
        for block in blocks {
            let declarations: Vec<(Node<'_>, Key)> = named_children(block)
                .into_iter()
                .map(unwrapped)
                .filter(|node| {
                    IMPLEMENTATIONS.contains(&node.kind()) || node.kind() == sx::FUNCTION_SIGNATURE
                })
                .map(|node| (node, key(node, source)))
                .filter(|(_, key)| key.0.is_some())
                .collect();
            let implemented: HashSet<&Key> = declarations
                .iter()
                .filter(|(node, _)| IMPLEMENTATIONS.contains(&node.kind()))
                .map(|(_, key)| key)
                .collect();
            let mut seen: HashSet<&Key> = HashSet::new();
            for (node, key) in &declarations {
                if node.kind() != sx::FUNCTION_SIGNATURE {
                    continue;
                }
                if implemented.contains(key) || seen.contains(key) {
                    folded.insert(node.start_byte());
                }
                seen.insert(key);
            }
        }
        folded
    }

    /// `implementation_signatures`: the signatures written directly above
    /// an implementation, in source order; none for any other node.
    pub fn implementation_signatures<'t>(declaration: Node<'t>, source: &[u8]) -> Vec<Node<'t>> {
        let (statement, signature_kind) = match declaration.kind() {
            sx::FUNCTION_DECLARATION | sx::GENERATOR_FUNCTION_DECLARATION => {
                (statement_of(declaration), sx::FUNCTION_SIGNATURE)
            }
            sx::METHOD_DEFINITION => (declaration, sx::METHOD_SIGNATURE),
            _ => return Vec::new(),
        };
        let own = key(declaration, source);
        if own.0.is_none() {
            return Vec::new();
        }
        let mut found = Vec::new();
        let mut sibling = statement.prev_named_sibling();
        while let Some(here) = sibling {
            if !BETWEEN.contains(&here.kind()) {
                let signature = unwrapped(here);
                if signature.kind() != signature_kind || key(signature, source) != own {
                    break;
                }
                found.push(signature);
            }
            sibling = here.prev_named_sibling();
        }
        found.reverse();
        found
    }
}

/// `_signature_docstring` after `extract_definition_docstring`: a
/// TypeScript implementation with no doc of its own keeps its first
/// signature's.
fn docstring<'t>(node: Node<'t>, reader: &Reader<'_, 't>) -> Value {
    let found = docs::definition_docstring(node, reader.source, &reader.siblings).or_else(|| {
        if !reader.grammar.is_typescript() {
            return None;
        }
        overloads::implementation_signatures(node, reader.source)
            .into_iter()
            .find_map(|signature| {
                docs::definition_docstring(signature, reader.source, &reader.siblings)
            })
    });
    found.map_or(Value::Null, Value::Text)
}

/// `_source`: a pattern's text with its runs of space made one, None for a
/// missing or empty one, which makes the whole list unreadable.
fn spelling(node: Option<Node<'_>>, source: &[u8]) -> Option<String> {
    let text = text(node?, source);
    (!text.is_empty()).then(|| split(&text).collect::<Vec<_>>().join(" "))
}

/// `_js_ts_pattern`.
fn pattern_entry(pattern: Option<Node<'_>>, optional: bool, source: &[u8]) -> Option<String> {
    if let Some(rest) = pattern.filter(|pattern| pattern.kind() == sx::REST_PATTERN) {
        let inner = named_children(rest).into_iter().next();
        return Some(format!("{REST_PREFIX}{}", spelling(inner, source)?));
    }
    let entry = spelling(pattern, source)?;
    Some(if optional {
        format!("{entry}{OPTIONAL_SUFFIX}")
    } else {
        entry
    })
}

/// `declared_positional_params(node, JS)` (`_js_ts`): one entry per slot,
/// `?` after one a call may leave out, `...` before a rest; None for a
/// signature, an overloaded implementation, a node with no list, or a list
/// with a slot it cannot spell.
fn positional_params(node: Node<'_>, source: &[u8]) -> Option<Vec<String>> {
    if SIGNATURES.contains(&node.kind())
        || !overloads::implementation_signatures(node, source).is_empty()
    {
        return None;
    }
    let Some(params) = node
        .child_by_field_name(sx::FIELD_PARAMETERS)
        .filter(|params| params.kind() == sx::FORMAL_PARAMETERS)
    else {
        let single = node.child_by_field_name(sx::FIELD_PARAMETER)?;
        return Some(vec![spelling(Some(single), source)?]);
    };
    let mut entries = Vec::new();
    for child in named_children(params) {
        if child.kind().contains(COMMENT_SUBSTRING) {
            continue;
        }
        if WRAPPED_PARAMETERS.contains(&child.kind()) {
            let pattern = child.child_by_field_name(sx::FIELD_PATTERN);
            if pattern.is_some_and(|pattern| pattern.kind() == sx::THIS) {
                continue;
            }
            let optional = child.kind() == sx::OPTIONAL_PARAMETER
                || child.child_by_field_name(sx::FIELD_VALUE).is_some();
            entries.push(pattern_entry(pattern, optional, source)?);
        } else if child.kind() == sx::ASSIGNMENT_PATTERN {
            // Its left side as written, a rest one too: only a damaged list
            // gives a rest parameter a default.
            let left = spelling(child.child_by_field_name(sx::FIELD_LEFT), source)?;
            entries.push(format!("{left}{OPTIONAL_SUFFIX}"));
        } else {
            entries.push(pattern_entry(Some(child), false, source)?);
        }
    }
    Some(entries)
}

/// `_annotation_text`: a node's stripped text, past a type annotation's
/// colon.
pub(super) fn annotation_text(node: Option<Node<'_>>, source: &[u8]) -> String {
    let Some(node) = node else {
        return String::new();
    };
    let text = text(node, source);
    let text = strip(&text);
    if node.kind() == sx::TYPE_ANNOTATION {
        strip(text.trim_start_matches(COLON)).to_owned()
    } else {
        text.to_owned()
    }
}

/// `type_facts_props(extract_type_facts(node, JS))`: the return annotation,
/// when there is one, and one parameter type per parameter (empty for an
/// unannotated one), when the node has a `parameters` field.
fn type_facts(node: Node<'_>, source: &[u8], properties: &mut Properties) {
    let returned = annotation_text(node.child_by_field_name(sx::FIELD_RETURN_TYPE), source);
    if !returned.is_empty() {
        properties.push((RETURN_TYPE, Value::Text(returned)));
    }
    if let Some(params) = node.child_by_field_name(sx::FIELD_PARAMETERS) {
        let types = named_children(params)
            .into_iter()
            .map(|child| {
                let annotation = WRAPPED_PARAMETERS
                    .contains(&child.kind())
                    .then(|| child.child_by_field_name(sx::FIELD_TYPE))
                    .flatten();
                annotation_text(annotation, source)
            })
            .collect();
        properties.push((PARAM_TYPES, Value::List(types)));
    }
}

/// `fingerprint_props`: the skeleton's digests, for a definition with a
/// body.
fn fingerprint(node: Node<'_>, rules: &Rules, properties: &mut Properties) {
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
fn anchor(node: Node<'_>, decorators: &[String], reader: &Reader<'_, '_>) -> (&'static str, Value) {
    let source = Source {
        bytes: Some(reader.source),
    };
    (
        ANCHOR_HASH,
        Value::Text(anchor_hash(node, decorators, source, reader.rules)),
    )
}

/// The properties a function and a method share: up to `is_exported`, then
/// the positional parameters, the type facts and the fingerprints; and the
/// decorators the anchor hash reads.
fn callable<'t>(node: Node<'t>, name: &str, reader: &Reader<'_, 't>) -> (Properties, Vec<String>) {
    let (modifiers, decorators) = modifiers_and_decorators(node, reader);
    let start = node.start_position();
    let (name_line, name_column) = name_start(node);
    let mut properties = vec![
        (NAME, Value::Text(name.to_owned())),
        (MODIFIERS, Value::List(modifiers)),
        (DECORATORS, Value::List(decorators.clone())),
        (START_LINE, line(start.row)),
        (START_COL, Value::Number(start.column)),
        (NAME_START_LINE, Value::Number(name_line)),
        (NAME_START_COL, Value::Number(name_column)),
        (END_LINE, line(node.end_position().row)),
        (DOCSTRING, docstring(node, reader)),
        (
            IS_EXPORTED,
            Value::Bool(reader.exports.is_exported(node, name, &reader.ancestry)),
        ),
    ];
    if let Some(params) = positional_params(node, reader.source) {
        properties.push((POSITIONAL_PARAMS, Value::List(params)));
    }
    type_facts(node, reader.source, &mut properties);
    fingerprint(node, reader.rules, &mut properties);
    (properties, decorators)
}

/// A function's properties (`_build_function_props`): `name` is the one it
/// registers under, which its export is judged by too.
pub fn function<'t>(node: Node<'t>, name: &str, reader: &Reader<'_, 't>) -> Properties {
    let (mut properties, decorators) = callable(node, name, reader);
    properties.push(anchor(node, &decorators, reader));
    decorated_start(node, &mut properties);
    properties
}

/// A function its module does not export, whatever it is written in.
pub fn unexport(properties: &mut Properties) {
    for (key, value) in properties.iter_mut() {
        if *key == IS_EXPORTED {
            *value = Value::Bool(false);
        }
    }
}

/// A method's properties (`ingest_method`).
pub fn method<'t>(node: Node<'t>, name: &str, reader: &Reader<'_, 't>) -> Properties {
    let (mut properties, decorators) = callable(node, name, reader);
    properties.push(anchor(node, &decorators, reader));
    decorated_start(node, &mut properties);
    if is_getter(node) {
        properties.push((IS_PROPERTY, Value::Bool(true)));
    }
    properties
}

/// A function the module extras register (`module_function_props`): none
/// of the highlights query's modifiers or decorators, nor the type facts or
/// decorated start the function pass writes; `name` is the one it is
/// registered by, which its export is judged by too.
pub fn module_function<'t>(node: Node<'t>, name: &str, reader: &Reader<'_, 't>) -> Properties {
    let start = node.start_position();
    let (name_line, name_column) = name_start(node);
    let mut properties = vec![
        (NAME, Value::Text(name.to_owned())),
        (MODIFIERS, Value::List(Vec::new())),
        (DECORATORS, Value::List(Vec::new())),
        (START_LINE, line(start.row)),
        (START_COL, Value::Number(start.column)),
        (NAME_START_LINE, Value::Number(name_line)),
        (NAME_START_COL, Value::Number(name_column)),
        (END_LINE, line(node.end_position().row)),
        (DOCSTRING, docstring(node, reader)),
        (
            IS_EXPORTED,
            Value::Bool(reader.exports.is_exported(node, name, &reader.ancestry)),
        ),
    ];
    if let Some(params) = positional_params(node, reader.source) {
        properties.push((POSITIONAL_PARAMS, Value::List(params)));
    }
    fingerprint(node, reader.rules, &mut properties);
    properties.push(anchor(node, &[], reader));
    properties
}

/// `_method_is_property`'s JS/TS rule: a `method_definition` with the `get`
/// keyword among its own children.
fn is_getter(node: Node<'_>) -> bool {
    node.kind() == sx::METHOD_DEFINITION
        && children(node).iter().any(|child| child.kind() == sx::GET)
}

/// A class's, interface's, enum's, type alias's or namespace's properties
/// (`_process_class_node`); `exported` is decided on its name.
pub fn declaration<'t>(node: Node<'t>, name: &str, reader: &Reader<'_, 't>) -> Properties {
    let (modifiers, decorators) = modifiers_and_decorators(node, reader);
    let start = node.start_position();
    let mut properties = vec![
        (NAME, Value::Text(name.to_owned())),
        (MODIFIERS, Value::List(modifiers)),
        (DECORATORS, Value::List(decorators.clone())),
        (START_LINE, line(start.row)),
        (START_COL, Value::Number(start.column)),
        (END_LINE, line(node.end_position().row)),
        (DOCSTRING, docstring(node, reader)),
        (
            IS_EXPORTED,
            Value::Bool(reader.exports.is_exported(node, name, &reader.ancestry)),
        ),
    ];
    properties.push(anchor(node, &decorators, reader));
    decorated_start(node, &mut properties);
    properties
}

/// A Module's properties (`_ingest_module_node`) but its paths and the
/// run's marks: its file's name, its documentation and its interface
/// fingerprint when it has them.
pub fn module(path: &str, docstring: Option<String>, interface: Option<String>) -> Properties {
    let file_name = path.rsplit(PATH_SEPARATOR).next().unwrap_or(path);
    let mut properties: Properties = vec![(NAME, Value::Text(file_name.to_owned()))];
    if let Some(docstring) = docstring.filter(|doc| !doc.is_empty()) {
        properties.push((DOCSTRING, Value::Text(docstring)));
    }
    if let Some(fingerprint) = interface.filter(|found| !found.is_empty()) {
        properties.push((INTERFACE_FINGERPRINT, Value::Text(fingerprint)));
    }
    properties
}

#[cfg(test)]
mod tests;
