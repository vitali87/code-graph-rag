//! The properties pass 2 writes on each Python definition's node, computed
//! where the engine reads the file (docs/reports/PHASE4_PYTHON.md, section 3).
//! Each is a port of the Python that writes it, rule for rule:
//!
//! - a function's (`_build_function_props` in
//!   `codebase_rag/parsers/function_ingest.py`): its name, modifiers and
//!   decorators, start, name token, end, docstring, whether it is exported,
//!   positional parameters, return and parameter types, AST fingerprints,
//!   anchor hash and decorated start;
//! - a method's (`ingest_method` in `codebase_rag/parsers/utils.py`): the
//!   same, with the other names its class gives it;
//! - a class's (`_process_class_node` in
//!   `codebase_rag/parsers/class_ingest/mixin.py`): its name, modifiers,
//!   decorators, start, end, docstring, whether it is exported, anchor hash,
//!   decorated start, the names it binds to no method, and whether only a
//!   type checker reads it;
//! - a module's name, docstring and interface fingerprint
//!   (`_ingest_module_node`).
//!
//! What is written on a method from more than its file, whether it is a
//! property and whether it overrides a standard library base's, the fold adds
//! (`methods`).
//!
//! The modifiers and decorators are what the highlights query captures in a
//! definition's header (`extract_modifiers_and_decorators`): the query of the
//! grammar compiled into the crate, the text its Python package's
//! `HIGHLIGHTS_QUERY` holds, followed by cgr's own
//! `queries/highlights/python.scm`, as `parser_loader._highlights_source`
//! joins them. `codebase_rag/tests/test_python_engine_definition_props.py`
//! holds the two texts equal, and every value here to Python's.

use std::sync::OnceLock;

use tree_sitter::{Node, Query};

use super::aliases::ClassBody;
use super::exports::{Exports, Place};
use super::syntax as py;
use super::{language, PYTHON_LANGUAGE};
use crate::engine::go::extract::{children, named_children, text};
use crate::engine::go::props::{
    anchor, captured_modifiers, fingerprint, line, name_start, Properties, Value, DECORATORS,
    DOCSTRING, END_LINE, IS_EXPORTED, MODIFIERS, NAME, NAME_START_COL, NAME_START_LINE,
    PARAM_TYPES, POSITIONAL_PARAMS, RETURN_TYPE, START_COL, START_LINE,
};
use crate::engine::ignore::python_str::strip;
use crate::engine::js_ts::props::{DECORATED_START_LINE, INTERFACE_FINGERPRINT};
use crate::grammars;
use crate::trees::Rules;

/// The keys neither Go nor JS/TS writes, each `codebase_rag/constants`'
/// `KEY_*` of its name (`NAMES`).
pub const MEMBER_ALIASES: &str = "member_aliases";
pub const OVERRIDES_EXTERNAL: &str = "overrides_external";
pub const NON_METHOD_MEMBERS: &str = "non_method_members";
pub const TYPE_CHECKING_ONLY: &str = "type_checking_only";

/// The graph's names the rows carry beyond Go's and JS/TS's, each as `(name
/// in codebase_rag/constants, value)`, which the Python suite holds to the
/// constants.
pub const NAMES: &[(&str, &str)] = &[
    ("KEY_MEMBER_ALIASES", MEMBER_ALIASES),
    ("KEY_NON_METHOD_MEMBERS", NON_METHOD_MEMBERS),
    ("KEY_OVERRIDES_EXTERNAL", OVERRIDES_EXTERNAL),
    ("KEY_TYPE_CHECKING_ONLY", TYPE_CHECKING_ONLY),
];

/// cgr's own `queries/highlights/python.scm`, which the parser loader appends
/// to the grammar's query.
pub const HIGHLIGHTS: &str = r#"(decorator) @function.decorator

[
  "async"
] @keyword.modifier
"#;

/// The quotes, newlines and blanks a docstring is read without
/// (`_get_docstring`).
const AROUND_A_DOCSTRING: [char; 4] = ['\'', '"', ' ', '\n'];
/// What ends the positional parameters (`_PY_KEYWORD_ONLY_BOUNDARIES`).
const KEYWORD_ONLY_BOUNDARIES: [&str; 2] = [py::KEYWORD_SEPARATOR, py::LIST_SPLAT_PATTERN];
/// The marks between parameters, which are none themselves.
const SEPARATORS: [&str; 2] = [py::KEYWORD_SEPARATOR, py::POSITIONAL_SEPARATOR];
/// The parameters that carry an annotation (`_PY_TYPED_TYPES`).
const TYPED_PARAMETERS: [&str; 2] = [py::TYPED_PARAMETER, py::TYPED_DEFAULT_PARAMETER];
/// The parameters with a `name` field (`cs.PY_NAMED_PARAMETER_TYPES`).
const NAMED_PARAMETERS: [&str; 2] = [py::DEFAULT_PARAMETER, py::TYPED_DEFAULT_PARAMETER];
/// Between the parts of a path from the root.
const PATH_SEPARATOR: char = '/';

/// The full highlights query text Python compiles (`_highlights_source`).
pub fn highlights_text() -> Option<String> {
    let package = grammars::grammar(PYTHON_LANGUAGE)?.highlights;
    Some(format!("{package}\n{HIGHLIGHTS}"))
}

/// The query, compiled once; None where it does not compile, as Python's is
/// None then and every definition has no modifiers.
fn highlights() -> Option<&'static Query> {
    static QUERY: OnceLock<Option<Query>> = OnceLock::new();
    QUERY
        .get_or_init(|| Query::new(&language()?, &highlights_text()?).ok())
        .as_ref()
}

/// What reading one file's properties keeps across its definitions.
pub struct Reader<'r, 't> {
    pub source: &'t [u8],
    pub rules: &'r Rules,
    pub exports: Exports<'r, 't>,
}

/// A definition as its properties are read: its node, the
/// `decorated_definition` around it, the name it registers under and where it
/// is written.
#[derive(Clone, Copy)]
pub struct Subject<'d, 't> {
    pub node: Node<'t>,
    pub decorated: Option<Node<'t>>,
    pub name: &'d str,
    pub place: Place,
    pub type_checking: bool,
}

/// `extract_modifiers_and_decorators`, read on the node that owns the
/// decorators up to the definition's body.
fn modifiers_and_decorators(subject: Subject<'_, '_>, source: &[u8]) -> (Vec<String>, Vec<String>) {
    let body = subject.node.child_by_field_name(py::FIELD_BODY);
    let header_end = body.map_or(subject.node.end_byte(), |body| body.start_byte());
    let owner = subject.decorated.unwrap_or(subject.node);
    highlights().map_or_else(Default::default, |query| {
        captured_modifiers(query, owner, header_end, source)
    })
}

/// `_get_docstring`: the string a definition's body or a module opens with,
/// None where its first statement is anything else. A tree whose root is an
/// error has neither.
fn docstring(node: Node<'_>, source: &[u8]) -> Option<String> {
    let statements = if node.kind() == py::MODULE {
        Some(node)
    } else {
        node.child_by_field_name(py::FIELD_BODY)
    };
    let first = statements?.child(0)?;
    let string = (first.kind() == py::EXPRESSION_STATEMENT)
        .then(|| first.child(0))
        .flatten()
        .filter(|child| child.kind() == py::STRING)?;
    let text = text(string, source);
    Some(text.trim_matches(AROUND_A_DOCSTRING).to_owned())
}

/// `_python_parameter_name`.
fn parameter_name(parameter: Node<'_>, source: &[u8]) -> Option<String> {
    let kind = parameter.kind();
    let name = if kind == py::IDENTIFIER {
        parameter
    } else if NAMED_PARAMETERS.contains(&kind) {
        parameter
            .child_by_field_name(py::FIELD_NAME)
            .filter(|name| name.kind() == py::IDENTIFIER)?
    } else if kind == py::TYPED_PARAMETER {
        let children = children(parameter).into_iter();
        children
            .into_iter()
            .find(|child| child.kind() == py::IDENTIFIER)?
    } else {
        return None;
    };
    Some(text(name, source))
}

/// `python_positional_parameter_names`: in order, the receiver kept, up to
/// the first `*`.
fn positional_params(parameters: &[Node<'_>], source: &[u8]) -> Vec<String> {
    parameters
        .iter()
        .take_while(|child| !KEYWORD_ONLY_BOUNDARIES.contains(&child.kind()))
        .filter_map(|child| parameter_name(*child, source))
        .collect()
}

/// `_text`: a node's stripped text.
fn stripped(node: Option<Node<'_>>, source: &[u8]) -> String {
    node.map(|node| strip(&text(node, source)).to_owned())
        .unwrap_or_default()
}

/// `type_facts_props(extract_type_facts(node, PYTHON))`: the return
/// annotation, when there is one, and one parameter type per parameter, empty
/// for an unannotated one.
fn type_facts(
    node: Node<'_>,
    parameters: Option<&[Node<'_>]>,
    source: &[u8],
    properties: &mut Properties,
) {
    let returned = stripped(node.child_by_field_name(py::FIELD_RETURN_TYPE), source);
    if !returned.is_empty() {
        properties.push((RETURN_TYPE, Value::Text(returned)));
    }
    if let Some(parameters) = parameters {
        let types = parameters
            .iter()
            .filter(|child| !SEPARATORS.contains(&child.kind()))
            .map(|child| {
                let annotated = TYPED_PARAMETERS.contains(&child.kind());
                let annotation = annotated.then(|| child.child_by_field_name(py::FIELD_TYPE));
                stripped(annotation.flatten(), source)
            })
            .collect();
        properties.push((PARAM_TYPES, Value::List(types)));
    }
}

/// What a class and a callable share after their name: their modifiers and
/// decorators, then where they start.
fn head(subject: Subject<'_, '_>, reader: &Reader<'_, '_>) -> (Properties, Vec<String>) {
    let (modifiers, decorators) = modifiers_and_decorators(subject, reader.source);
    let start = subject.node.start_position();
    let properties = vec![
        (NAME, Value::Text(subject.name.to_owned())),
        (MODIFIERS, Value::List(modifiers)),
        (DECORATORS, Value::List(decorators.clone())),
        (START_LINE, line(start.row)),
        (START_COL, Value::Number(start.column)),
    ];
    (properties, decorators)
}

/// Where they end, their docstring and whether they are exported.
fn tail(subject: Subject<'_, '_>, reader: &Reader<'_, '_>, properties: &mut Properties) {
    let exported = reader.exports.is_exported(subject.name, subject.place);
    properties.extend([
        (END_LINE, line(subject.node.end_position().row)),
        (
            DOCSTRING,
            docstring(subject.node, reader.source).map_or(Value::Null, Value::Text),
        ),
        (IS_EXPORTED, Value::Bool(exported)),
    ]);
}

/// The hash of the source as written, and the first decorator's line when it
/// is above the definition's own (`decorated_start_props`).
fn anchored(
    subject: Subject<'_, '_>,
    decorators: &[String],
    reader: &Reader<'_, '_>,
    properties: &mut Properties,
) {
    properties.push(anchor(
        subject.node,
        decorators,
        reader.source,
        reader.rules,
    ));
    let first = subject.decorated.map(|owner| owner.start_position().row);
    if let Some(first) = first.filter(|first| *first < subject.node.start_position().row) {
        properties.push((DECORATED_START_LINE, line(first)));
    }
}

/// A function's properties, and a method's but its other names.
pub fn callable(subject: Subject<'_, '_>, reader: &Reader<'_, '_>) -> Properties {
    let (mut properties, decorators) = head(subject, reader);
    let (name_line, name_column) = name_start(subject.node);
    properties.extend([
        (NAME_START_LINE, Value::Number(name_line)),
        (NAME_START_COL, Value::Number(name_column)),
    ]);
    tail(subject, reader, &mut properties);
    let parameters = subject
        .node
        .child_by_field_name(py::FIELD_PARAMETERS)
        .map(named_children);
    let positional = positional_params(parameters.as_deref().unwrap_or_default(), reader.source);
    properties.push((POSITIONAL_PARAMS, Value::List(positional)));
    type_facts(
        subject.node,
        parameters.as_deref(),
        reader.source,
        &mut properties,
    );
    fingerprint(subject.node, reader.rules, &mut properties);
    anchored(subject, &decorators, reader, &mut properties);
    properties
}

/// A method's properties: a function's, and its other names in its class.
pub fn method(subject: Subject<'_, '_>, class: &ClassBody, reader: &Reader<'_, '_>) -> Properties {
    let mut properties = callable(subject, reader);
    if let Some(aliases) = class.aliases.get(&subject.node.id()) {
        properties.push((MEMBER_ALIASES, Value::List(aliases.clone())));
    }
    properties
}

/// A class's properties, `body` what its body binds.
pub fn class(subject: Subject<'_, '_>, body: &ClassBody, reader: &Reader<'_, '_>) -> Properties {
    let (mut properties, decorators) = head(subject, reader);
    tail(subject, reader, &mut properties);
    anchored(subject, &decorators, reader, &mut properties);
    if !body.non_method.is_empty() {
        properties.push((NON_METHOD_MEMBERS, Value::List(body.non_method.clone())));
    }
    if subject.type_checking {
        properties.push((TYPE_CHECKING_ONLY, Value::Bool(true)));
    }
    properties
}

/// A Module's properties but its paths and the run's marks: its file's name,
/// and its docstring and interface fingerprint when it has them.
pub fn module(path: &str, root: Node<'_>, source: &[u8], interface: Option<String>) -> Properties {
    let file_name = path.rsplit(PATH_SEPARATOR).next().unwrap_or(path);
    let filled = |text: &String| !text.is_empty();
    let mut properties: Properties = vec![(NAME, Value::Text(file_name.to_owned()))];
    if let Some(docstring) = docstring(root, source).filter(filled) {
        properties.push((DOCSTRING, Value::Text(docstring)));
    }
    if let Some(fingerprint) = interface.filter(filled) {
        properties.push((INTERFACE_FINGERPRINT, Value::Text(fingerprint)));
    }
    properties
}
