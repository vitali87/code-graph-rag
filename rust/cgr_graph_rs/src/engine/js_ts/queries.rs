//! The tree-sitter queries pass 2's JS/TS passes run after the class pass,
//! and the imports pass's, with the captures they yield as Python reads
//! them (`sorted_captures`).
//!
//! Each text is the constant of the same name in
//! `codebase_rag/constants/ast_js.py` (`TEXTS`, which
//! `codebase_rag/tests/test_js_ts_engine_definition_props.py` holds equal
//! to the constants), compiled once per grammar. Python zips a query's
//! capture lists by position, so a capture list must be the very nodes, in
//! the very order, Python's holds. py-tree-sitter's `captures` keeps the
//! captures of the matches that pass the query's `#eq?` predicates, each
//! node once under each name (it gathers them as a dict's keys): one
//! `Object.create(A.prototype, B.prototype)` matches twice, once for each
//! argument, and holds its child once. The lists are then sorted by start
//! and end byte, ties left in the order first met.

use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use tree_sitter::{Node, Query, QueryCursor, StreamingIterator};

use super::Grammar;

/// The queries, by the name of the constant that holds each in
/// `constants/ast_js.py`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pass {
    PrototypeInheritance,
    PrototypeMethod,
    ObjectMethod,
    MethodDefinition,
    ObjectArrow,
    AssignmentArrow,
    AssignmentFunction,
    CommonjsDestructure,
    CommonjsExportsFunction,
    CommonjsDirectExport,
    CommonjsModuleExports,
    Es6ExportConst,
    Es6ExportFunction,
    CallStatement,
    Imports,
}

impl Pass {
    const ALL: [Pass; 15] = [
        Pass::PrototypeInheritance,
        Pass::PrototypeMethod,
        Pass::ObjectMethod,
        Pass::MethodDefinition,
        Pass::ObjectArrow,
        Pass::AssignmentArrow,
        Pass::AssignmentFunction,
        Pass::CommonjsDestructure,
        Pass::CommonjsExportsFunction,
        Pass::CommonjsDirectExport,
        Pass::CommonjsModuleExports,
        Pass::Es6ExportConst,
        Pass::Es6ExportFunction,
        Pass::CallStatement,
        Pass::Imports,
    ];

    fn slot(self) -> usize {
        Pass::ALL
            .iter()
            .position(|pass| *pass == self)
            .unwrap_or_default()
    }

    /// The query's text.
    pub fn text(self) -> &'static str {
        match self {
            Pass::PrototypeInheritance => PROTOTYPE_INHERITANCE,
            Pass::PrototypeMethod => PROTOTYPE_METHOD,
            Pass::ObjectMethod => OBJECT_METHOD,
            Pass::MethodDefinition => METHOD_DEFINITION,
            Pass::ObjectArrow => OBJECT_ARROW,
            Pass::AssignmentArrow => ASSIGNMENT_ARROW,
            Pass::AssignmentFunction => ASSIGNMENT_FUNCTION,
            Pass::CommonjsDestructure => COMMONJS_DESTRUCTURE,
            Pass::CommonjsExportsFunction => COMMONJS_EXPORTS_FUNCTION,
            Pass::CommonjsDirectExport => COMMONJS_DIRECT_EXPORT,
            Pass::CommonjsModuleExports => COMMONJS_MODULE_EXPORTS,
            Pass::Es6ExportConst => ES6_EXPORT_CONST,
            Pass::Es6ExportFunction => ES6_EXPORT_FUNCTION,
            Pass::CallStatement => CALL_STATEMENT,
            Pass::Imports => IMPORTS,
        }
    }
}

const PROTOTYPE_INHERITANCE: &str = r#"
(assignment_expression
  left: (member_expression
    object: (identifier) @child_class
    property: (property_identifier) @prototype (#eq? @prototype "prototype"))
  right: (call_expression
    function: (member_expression
      object: (identifier) @object_name (#eq? @object_name "Object")
      property: (property_identifier) @create_method (#eq? @create_method "create"))
    arguments: (arguments
      (member_expression
        object: (identifier) @parent_class
        property: (property_identifier) @parent_prototype (#eq? @parent_prototype "prototype")))))
"#;

const PROTOTYPE_METHOD: &str = r#"
(assignment_expression
  left: (member_expression
    object: (member_expression
      object: (identifier) @constructor_name
      property: (property_identifier) @prototype_keyword (#eq? @prototype_keyword "prototype"))
    property: (property_identifier) @method_name)
  right: [(function_expression) (generator_function)] @method_function)
"#;

const OBJECT_METHOD: &str = r#"
(pair
  key: (property_identifier) @method_name
  value: [(function_expression) (generator_function)] @method_function)
"#;

const METHOD_DEFINITION: &str = r#"
(object
  (method_definition
    name: (property_identifier) @method_name) @method_function)
"#;

const OBJECT_ARROW: &str = r#"
(object
  (pair
    (property_identifier) @method_name
    (arrow_function) @arrow_function))
"#;

const ASSIGNMENT_ARROW: &str = r#"
(assignment_expression
  (member_expression) @member_expr
  (arrow_function) @arrow_function)
"#;

const ASSIGNMENT_FUNCTION: &str = r#"
(assignment_expression
  (member_expression) @member_expr
  [(function_expression) (generator_function)] @function_expr)
"#;

const COMMONJS_DESTRUCTURE: &str = r#"
(lexical_declaration
  (variable_declarator
    name: (object_pattern)
    value: (call_expression
      function: (identifier) @func (#eq? @func "require")
    )
  ) @variable_declarator
)
"#;

const COMMONJS_EXPORTS_FUNCTION: &str = r#"
(assignment_expression
  left: (member_expression
    object: (identifier) @exports_obj
    property: (property_identifier) @export_name)
  right: [(function_expression) (arrow_function)] @export_function)
"#;

const COMMONJS_DIRECT_EXPORT: &str = r#"
(assignment_expression
  left: (member_expression
    object: (identifier) @module_obj
    property: (property_identifier) @exports_prop)
  right: [(function_expression) (arrow_function) (call_expression)] @export_function)
"#;

const COMMONJS_MODULE_EXPORTS: &str = r#"
(assignment_expression
  left: (member_expression
    object: (member_expression
      object: (identifier) @module_obj
      property: (property_identifier) @exports_prop)
    property: (property_identifier) @export_name)
  right: [(function_expression) (arrow_function)] @export_function)
"#;

const ES6_EXPORT_CONST: &str = r#"
(export_statement
  (lexical_declaration
    (variable_declarator
      name: (identifier) @export_name
      value: [(function_expression) (arrow_function)] @export_function)))
"#;

const ES6_EXPORT_FUNCTION: &str = r#"
(export_statement
  [(function_declaration) (generator_function_declaration)] @export_function)
"#;

const CALL_STATEMENT: &str =
    "(expression_statement [(call_expression) (await_expression) (unary_expression)]) @statement";

/// The imports query the parser loader builds from the spec's import node
/// types (`_build_combined_import_pattern`): only its `import` captures are
/// read.
const IMPORTS: &str = "(import_statement) @import (lexical_declaration) @import \
(variable_declaration) @import (export_statement) @import";

/// Each query's text by the name of the constant that holds it in
/// `codebase_rag/constants/ast_js.py`; the imports query is the parser
/// loader's, which the Python suite builds to compare.
pub const TEXTS: &[(&str, &str)] = &[
    ("JS_PROTOTYPE_INHERITANCE_QUERY", PROTOTYPE_INHERITANCE),
    ("JS_PROTOTYPE_METHOD_QUERY", PROTOTYPE_METHOD),
    ("JS_OBJECT_METHOD_QUERY", OBJECT_METHOD),
    ("JS_METHOD_DEF_QUERY", METHOD_DEFINITION),
    ("JS_OBJECT_ARROW_QUERY", OBJECT_ARROW),
    ("JS_ASSIGNMENT_ARROW_QUERY", ASSIGNMENT_ARROW),
    ("JS_ASSIGNMENT_FUNCTION_QUERY", ASSIGNMENT_FUNCTION),
    ("JS_COMMONJS_DESTRUCTURE_QUERY", COMMONJS_DESTRUCTURE),
    (
        "JS_COMMONJS_EXPORTS_FUNCTION_QUERY",
        COMMONJS_EXPORTS_FUNCTION,
    ),
    ("JS_COMMONJS_DIRECT_EXPORT_QUERY", COMMONJS_DIRECT_EXPORT),
    ("JS_COMMONJS_MODULE_EXPORTS_QUERY", COMMONJS_MODULE_EXPORTS),
    ("JS_ES6_EXPORT_CONST_QUERY", ES6_EXPORT_CONST),
    ("JS_ES6_EXPORT_FUNCTION_QUERY", ES6_EXPORT_FUNCTION),
    ("JS_CALL_STATEMENT_QUERY", CALL_STATEMENT),
    ("imports", IMPORTS),
];

/// Each grammar's compiled queries; None for one that does not compile,
/// which Python's `except` turns into no captures.
fn compiled(grammar: Grammar, pass: Pass) -> Option<&'static Query> {
    static QUERIES: [OnceLock<Option<Query>>; 3 * Pass::ALL.len()] =
        [const { OnceLock::new() }; 3 * Pass::ALL.len()];
    let slot = Grammar::ALL
        .iter()
        .position(|each| *each == grammar)
        .unwrap_or_default();
    QUERIES[slot * Pass::ALL.len() + pass.slot()]
        .get_or_init(|| Query::new(&grammar.language(), pass.text()).ok())
        .as_ref()
}

/// A query's captures over a tree, by capture name, as `sorted_captures`
/// gives them.
pub struct Captures<'t> {
    found: HashMap<&'static str, Vec<Node<'t>>>,
}

impl<'t> Captures<'t> {
    /// `sorted_captures(QueryCursor(query), root)`.
    pub fn of(pass: Pass, grammar: Grammar, root: Node<'t>, source: &[u8]) -> Captures<'t> {
        let mut found: HashMap<&'static str, Vec<Node<'t>>> = HashMap::new();
        if let Some(query) = compiled(grammar, pass) {
            let names = query.capture_names();
            let mut seen: HashSet<(u32, usize)> = HashSet::new();
            let mut cursor = QueryCursor::new();
            let mut matches = cursor.matches(query, root, source);
            while let Some(matched) = matches.next() {
                for capture in matched.captures() {
                    if !seen.insert((capture.index, capture.node.id())) {
                        continue;
                    }
                    found
                        .entry(names[capture.index as usize])
                        .or_default()
                        .push(capture.node);
                }
            }
        }
        for nodes in found.values_mut() {
            nodes.sort_by_key(|node| (node.start_byte(), node.end_byte()));
        }
        Captures { found }
    }

    /// The nodes captured under `name`, none when there are none.
    pub fn get(&self, name: &str) -> &[Node<'t>] {
        self.found.get(name).map_or(&[], Vec::as_slice)
    }
}
