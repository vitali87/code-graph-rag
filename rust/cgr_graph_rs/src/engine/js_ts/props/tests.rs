//! The properties pass 2 writes on a JS/TS definition, on the corners of
//! each: the highlights query's modifiers and decorators, the parameter
//! shapes, annotations, overloads and getters.

use tree_sitter::Node;

use super::*;
use crate::engine::js_ts::ancestry::Ancestry;
use crate::engine::js_ts::exports::Exports;
use crate::engine::js_ts::Parsers;
use crate::trees::tests::rules;

/// The properties of the first node of `kind` in `source`, read as
/// `method` reads a member.
fn props_of(grammar: Grammar, source: &str, kind: &str) -> Properties {
    let tree = Parsers::default()
        .of(grammar)
        .unwrap()
        .parse(source.as_bytes(), None)
        .unwrap();
    let root = tree.root_node();
    let trees = rules();
    let reader = Reader {
        grammar,
        source: source.as_bytes(),
        rules: &trees,
        siblings: SiblingIndex::default(),
        exports: Exports::new(root, source.as_bytes()),
        ancestry: Ancestry::of(root),
    };
    let node = first(root, kind).unwrap_or_else(|| panic!("no {kind}"));
    method(node, "name", &reader)
}

fn first<'t>(root: Node<'t>, kind: &str) -> Option<Node<'t>> {
    let mut pending = vec![root];
    while let Some(node) = pending.pop() {
        if node.kind() == kind {
            return Some(node);
        }
        let mut found = children(node);
        found.reverse();
        pending.extend(found);
    }
    None
}

fn value<'p>(properties: &'p Properties, key: &str) -> Option<&'p Value> {
    properties
        .iter()
        .find(|(name, _)| *name == key)
        .map(|(_, value)| value)
}

fn list(items: &[&str]) -> Value {
    Value::List(items.iter().map(|item| (*item).to_owned()).collect())
}

#[test]
fn every_highlights_query_compiles_for_its_grammar() {
    for grammar in Grammar::ALL {
        assert!(highlights(grammar).is_some(), "{grammar:?}");
        assert!(highlights_text(grammar).ends_with("@keyword.modifier\n"));
    }
}

#[test]
fn modifiers_are_read_in_the_header_and_decorators_above_a_member() {
    let typescript = props_of(
        Grammar::TypeScript,
        "class A {\n  @dec\n  @other()\n  public static async m(): void { const x = async () => 1; }\n}\n",
        "method_definition",
    );
    assert_eq!(
        value(&typescript, MODIFIERS),
        Some(&list(&["public", "static", "async"]))
    );
    assert_eq!(
        value(&typescript, DECORATORS),
        Some(&list(&["@dec", "@other()"]))
    );
    assert_eq!(
        value(&typescript, DECORATED_START_LINE),
        Some(&Value::Number(2))
    );
    let exported = props_of(
        Grammar::JavaScript,
        "export default async function f() {}\n",
        "function_declaration",
    );
    assert_eq!(
        value(&exported, MODIFIERS),
        Some(&list(&["export", "default", "async"]))
    );
}

#[test]
fn each_parameter_shape_takes_its_place() {
    let source =
        "function f(this: W, a: number, b?: string, c = 1, { d }: T, [e], ...f: number[]) {}\n";
    let found = props_of(Grammar::TypeScript, source, "function_declaration");
    assert_eq!(
        value(&found, POSITIONAL_PARAMS),
        Some(&list(&["a", "b?", "c?", "{ d }", "[e]", "...f"]))
    );
    assert_eq!(
        value(&found, PARAM_TYPES),
        Some(&list(&["W", "number", "string", "", "T", "", "number[]"]))
    );
    let javascript = props_of(
        Grammar::JavaScript,
        "function f(a, b = 2, ...c) {}\n",
        "function_declaration",
    );
    assert_eq!(
        value(&javascript, POSITIONAL_PARAMS),
        Some(&list(&["a", "b?", "...c"]))
    );
    let single = props_of(Grammar::JavaScript, "const g = x => x;\n", "arrow_function");
    assert_eq!(value(&single, POSITIONAL_PARAMS), Some(&list(&["x"])));
    assert_eq!(value(&single, PARAM_TYPES), None);
}

#[test]
fn a_signature_or_an_overloaded_implementation_has_no_positional_list() {
    let source = "function f(a: string): void;\nfunction f(a: any): number { return 1; }\n";
    let implementation = props_of(Grammar::TypeScript, source, "function_declaration");
    assert_eq!(value(&implementation, POSITIONAL_PARAMS), None);
    assert_eq!(
        value(&implementation, RETURN_TYPE),
        Some(&Value::Text("number".to_owned()))
    );
    let signature = props_of(Grammar::TypeScript, source, "function_signature");
    assert_eq!(value(&signature, POSITIONAL_PARAMS), None);
}

#[test]
fn a_rest_parameter_a_damaged_list_gives_a_default_keeps_its_spelling() {
    let source = "function on(...fn, 'next' = own, go) {}\n";
    let found = props_of(Grammar::JavaScript, source, "function_declaration");
    assert_eq!(
        value(&found, POSITIONAL_PARAMS),
        Some(&Value::List(vec!["...fn?".to_owned(), "go".to_owned()]))
    );
}

#[test]
fn an_implementation_with_no_doc_takes_its_first_signatures() {
    let source = "/** first */\nfunction f(a: string): void;\n/** second */\nfunction f(a: number): void;\nfunction f(a: any) {}\n";
    let found = props_of(Grammar::TypeScript, source, "function_declaration");
    assert_eq!(
        value(&found, DOCSTRING),
        Some(&Value::Text("first".to_owned()))
    );
}

#[test]
fn a_getter_is_a_property_and_a_method_named_get_is_not() {
    let getter = props_of(
        Grammar::JavaScript,
        "class A { static get x() { return 1; } }\n",
        "method_definition",
    );
    assert_eq!(value(&getter, IS_PROPERTY), Some(&Value::Bool(true)));
    let named_get = props_of(
        Grammar::JavaScript,
        "class A { get() { return 1; } }\n",
        "method_definition",
    );
    assert_eq!(value(&named_get, IS_PROPERTY), None);
}

#[test]
fn the_folded_signatures_are_those_beside_an_implementation_or_after_their_first() {
    let source = concat!(
        "function f(): void;\nfunction f() {}\n",
        "declare function g(): void;\ndeclare function g(a: number): void;\n",
        "namespace N { function f(): void; }\n",
    );
    let tree = Parsers::default()
        .of(Grammar::TypeScript)
        .unwrap()
        .parse(source.as_bytes(), None)
        .unwrap();
    let mut signatures = Vec::new();
    let mut pending = vec![tree.root_node()];
    while let Some(node) = pending.pop() {
        if node.kind() == sx::FUNCTION_SIGNATURE {
            signatures.push(node);
        }
        pending.extend(children(node));
    }
    signatures.sort_by_key(Node::start_byte);
    let folded = overloads::folded(&signatures, source.as_bytes());
    let rows: Vec<usize> = signatures
        .iter()
        .filter(|node| folded.contains(&node.start_byte()))
        .map(|node| node.start_position().row)
        .collect();
    assert_eq!(rows, [0, 3]);
}
