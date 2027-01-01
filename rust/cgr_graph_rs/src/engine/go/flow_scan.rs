//! What the callable-flow closure of a sync reads of a Go file
//! (`FileFlowFunctions` in `codebase_rag/parsers/callable_flow_scope.py`,
//! issue #3781): each function's parameters, those it calls, those it hands
//! on to another call and the names it returns; the types it declares; and
//! what its calls hand on and the factories whose result it calls.
//!
//! The closure reads every file a sync re-parses, and every file defining a
//! name those files' calls go through. Read through py-tree-sitter, one
//! sync of golang/tools after an edit spent 13 of its 47 seconds there,
//! reading 1,361 files; here each file is parsed and read on the engine's
//! pool. Each answer is the Python scan's for the same bytes, which stays
//! the reference: the closure reads a Go file here only while Go is on the
//! engine, and `test_go_flow_scan.py` compares the two.
//!
//! Python reads every language's forms with one set of node kinds; only
//! Go's are here, the others naming nodes the Go grammar has none of (the
//! test checks that too). So: a call is a `call_expression`; a member is a
//! `selector_expression`, named by its `field`; a return hands back an
//! `identifier` or a `selector_expression`; a function written in place is
//! a `func_literal`; `x := factory()` is a `short_var_declaration`; and no
//! Go argument is a keyword, nor is a cast peeled off one.

use std::collections::HashSet;

use tree_sitter::Node;

use super::extract::{callable_params, children, named_children, parameter_names, text};
use super::go_parser;
use super::syntax::{
    CALL_EXPRESSION, COMMA, COMMENT, EXPRESSION_LIST, FIELD_ARGUMENTS, FIELD_BODY, FIELD_FIELD,
    FIELD_FUNCTION, FIELD_LEFT, FIELD_NAME, FIELD_RIGHT, FUNCTION_DECLARATION, FUNC_LITERAL,
    IDENTIFIER, METHOD_DECLARATION, RETURN_STATEMENT, SELECTOR_EXPRESSION, SHORT_VAR_DECLARATION,
    TYPE_ALIAS, TYPE_SPEC,
};
use crate::engine::read::wide_source;
use crate::engine::Engine;

/// A call handing on the function's own parameter at `parameter`, at the
/// callee's `position` (`_Forward`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Forward {
    pub callee: String,
    pub position: usize,
    pub parameter: usize,
}

/// One function or method (`_Function`): Go returns no call's result the
/// scan reads, so it has no `called`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Function {
    pub name: String,
    pub parameters: Vec<String>,
    /// The positions of the parameters it calls.
    pub invoked: Vec<usize>,
    pub forwards: Vec<Forward>,
    /// The simple names its own returns hand back.
    pub returned: Vec<String>,
}

/// One argument a call hands on (`_Handed`): at `position`, a name, or
/// with none a function written in place.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Handed {
    pub callee: String,
    pub position: usize,
    pub name: Option<String>,
}

/// A Go file as the closure reads it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FlowScan {
    pub functions: Vec<Function>,
    /// The names of the types it declares.
    pub classes: Vec<String>,
    /// The factories whose result its calls call (`f := factory(); f(cb)`).
    pub factories: Vec<String>,
    pub handed: Vec<Handed>,
    /// The locals it assigns from a call.
    pub assigned: Vec<String>,
}

impl Engine {
    /// Each of `sources`, a Go file's bytes, parsed and read on the pool;
    /// None for a parse that did not finish. The results keep the order of
    /// `sources`.
    pub fn go_flow_scans(&self, sources: &[Vec<u8>]) -> Vec<Option<FlowScan>> {
        self.map_init_ordered(sources, go_parser, |parser, source| {
            let parser = parser.as_mut()?;
            // As `grammar_bytes` hands the grammar a wide source.
            let wide = wide_source(source);
            let source = wide.as_deref().unwrap_or(source);
            let tree = parser.parse(source, None)?;
            Some(scan(tree.root_node(), source))
        })
    }
}

/// What the closure reads of the file under `root`, in one walk of the
/// whole tree: the functions and classes queries' captures and the calls
/// `_file_calls` reads meet every node in the same order.
pub fn scan(root: Node<'_>, source: &[u8]) -> FlowScan {
    let mut functions = Vec::new();
    let mut types = Vec::new();
    let mut handed = Vec::new();
    let mut bound: Vec<(String, String)> = Vec::new();
    let mut called: HashSet<String> = HashSet::new();
    let mut stack = vec![root];
    let mut cursor = root.walk();
    while let Some(node) = stack.pop() {
        stack.extend(node.children(&mut cursor));
        match node.kind() {
            FUNCTION_DECLARATION | METHOD_DECLARATION => functions.push(node),
            TYPE_SPEC | TYPE_ALIAS => types.push(node),
            SHORT_VAR_DECLARATION => bound.extend(bindings(node, source)),
            CALL_EXPRESSION => record_call(node, source, &mut called, &mut handed),
            _ => {}
        }
    }
    // Each capture's nodes by start and end byte (`sorted_captures`).
    for nodes in [&mut functions, &mut types] {
        nodes.sort_by_key(|node| (node.start_byte(), node.end_byte()));
    }
    // `_file_calls`: a factory is what a local called by name is bound to.
    let mut factories: Vec<String> = bound
        .iter()
        .filter(|(variable, _)| called.contains(variable))
        .map(|(_, factory)| factory.clone())
        .collect();
    factories.sort_unstable();
    factories.dedup();
    let mut assigned: Vec<String> = bound.into_iter().map(|(variable, _)| variable).collect();
    assigned.sort_unstable();
    assigned.dedup();
    FlowScan {
        functions: functions
            .into_iter()
            .filter_map(|node| function(node, source))
            .collect(),
        classes: types
            .into_iter()
            .filter_map(|node| node.child_by_field_name(FIELD_NAME))
            .map(|name| text(name, source))
            .filter(|name| !name.is_empty())
            .collect(),
        factories,
        handed,
        assigned,
    }
}

/// A function as `FileFlowFunctions` reads it; None for one with no name.
fn function(node: Node<'_>, source: &[u8]) -> Option<Function> {
    let name = node
        .child_by_field_name(FIELD_NAME)
        .filter(|name| !name.byte_range().is_empty())
        .map(|name| text(name, source))?;
    let parameters = parameter_names(node, source);
    let mut invoked: Vec<usize> = callable_params(node, source)
        .into_iter()
        .map(|(_, index)| index)
        .collect();
    invoked.sort_unstable();
    invoked.dedup();
    let forwards = forwards(node, &parameters, source);
    Some(Function {
        name,
        returned: returned_names(node, source),
        parameters,
        invoked,
        forwards,
    })
}

/// `_written_name`: a member by its own name (`pkg.Run` is `Run`), any
/// other node by its text; None for no text.
fn written_name(node: Node<'_>, source: &[u8]) -> Option<String> {
    if node.kind() == SELECTOR_EXPRESSION {
        return written_name(node.child_by_field_name(FIELD_FIELD)?, source);
    }
    Some(text(node, source)).filter(|name| !name.is_empty())
}

/// `_arguments`: a call's arguments, each at its place among the argument
/// list's named children.
fn arguments(call: Node<'_>) -> Vec<Node<'_>> {
    call.child_by_field_name(FIELD_ARGUMENTS)
        .map(named_children)
        .unwrap_or_default()
}

/// `_forwards`: the calls handing on one of `parameters` as an argument by
/// itself, met in the scan's order.
fn forwards(node: Node<'_>, parameters: &[String], source: &[u8]) -> Vec<Forward> {
    let mut found = Vec::new();
    let Some(body) = node.child_by_field_name(FIELD_BODY) else {
        return found;
    };
    if parameters.is_empty() {
        return found;
    }
    // A name given twice is the later parameter, as a dict keeps it.
    let index = |name: &str| parameters.iter().rposition(|held| held == name);
    let mut stack = vec![body];
    let mut cursor = body.walk();
    while let Some(current) = stack.pop() {
        stack.extend(current.children(&mut cursor));
        if current.kind() != CALL_EXPRESSION {
            continue;
        }
        let Some(callee) = current
            .child_by_field_name(FIELD_FUNCTION)
            .and_then(|callee| written_name(callee, source))
        else {
            continue;
        };
        for (position, value) in arguments(current).into_iter().enumerate() {
            if value.kind() != IDENTIFIER {
                continue;
            }
            if let Some(parameter) = index(&text(value, source)) {
                found.push(Forward {
                    callee: callee.clone(),
                    position,
                    parameter,
                });
            }
        }
    }
    found
}

/// `_returned_names`: the names the function's own returns hand back, a
/// declaration nested in it skipped, a closure's returns counted.
fn returned_names(node: Node<'_>, source: &[u8]) -> Vec<String> {
    let mut returned: Vec<String> = Vec::new();
    let mut cursor = node.walk();
    let mut stack: Vec<Node<'_>> = node.children(&mut cursor).collect();
    while let Some(current) = stack.pop() {
        if matches!(
            current.kind(),
            FUNCTION_DECLARATION | METHOD_DECLARATION | TYPE_SPEC | TYPE_ALIAS
        ) {
            continue;
        }
        stack.extend(current.children(&mut cursor));
        if current.kind() != RETURN_STATEMENT {
            continue;
        }
        for value in named_children(current) {
            let Some(value) = single_value(value) else {
                continue;
            };
            if !matches!(value.kind(), IDENTIFIER | SELECTOR_EXPRESSION) {
                continue;
            }
            if let Some(name) = written_name(value, source) {
                if !returned.contains(&name) {
                    returned.push(name);
                }
            }
        }
    }
    returned
}

/// `_unwrap_single_expression_list`: a return's one value; None for two or
/// more.
fn single_value(node: Node<'_>) -> Option<Node<'_>> {
    if node.kind() != EXPRESSION_LIST {
        return Some(node);
    }
    if children(node).iter().any(|child| child.kind() == COMMA) {
        return None;
    }
    match uncommented(node).as_slice() {
        [value] => Some(*value),
        _ => None,
    }
}

/// `_go_binding`: each `name := factory(...)` pair of a declaration, the
/// names and values paired in order.
fn bindings(node: Node<'_>, source: &[u8]) -> Vec<(String, String)> {
    let (Some(left), Some(right)) = (
        node.child_by_field_name(FIELD_LEFT),
        node.child_by_field_name(FIELD_RIGHT),
    ) else {
        return Vec::new();
    };
    uncommented(left)
        .into_iter()
        .zip(uncommented(right))
        .filter(|(name, call)| name.kind() == IDENTIFIER && call.kind() == CALL_EXPRESSION)
        .filter_map(|(name, call)| {
            let variable = Some(text(name, source)).filter(|variable| !variable.is_empty())?;
            let factory = written_name(call.child_by_field_name(FIELD_FUNCTION)?, source)?;
            Some((variable, factory))
        })
        .collect()
}

/// A list's named children but its comments.
fn uncommented(list: Node<'_>) -> Vec<Node<'_>> {
    named_children(list)
        .into_iter()
        .filter(|child| child.kind() != COMMENT)
        .collect()
}

/// `_record_call_node`: a bare callee is called by name, and each name or
/// function written in place handed to the callee is noted.
fn record_call(
    node: Node<'_>,
    source: &[u8],
    called: &mut HashSet<String>,
    handed: &mut Vec<Handed>,
) {
    let Some(callee) = node.child_by_field_name(FIELD_FUNCTION) else {
        return;
    };
    if callee.kind() == IDENTIFIER {
        let name = text(callee, source);
        if !name.is_empty() {
            called.insert(name);
        }
    }
    let Some(callee_name) = written_name(callee, source) else {
        return;
    };
    for (position, value) in arguments(node).into_iter().enumerate() {
        let name = match value.kind() {
            FUNC_LITERAL => None,
            IDENTIFIER | SELECTOR_EXPRESSION => match written_name(value, source) {
                Some(name) => Some(name),
                None => continue,
            },
            _ => continue,
        };
        handed.push(Handed {
            callee: callee_name.clone(),
            position,
            name,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::go::language;
    use tree_sitter::Parser;

    fn read(source: &str) -> FlowScan {
        let mut parser = Parser::new();
        parser.set_language(&language()).unwrap();
        let tree = parser.parse(source, None).unwrap();
        scan(tree.root_node(), source.as_bytes())
    }

    #[test]
    fn a_function_calling_its_parameter_names_its_place() {
        let found = read("package p\n\nfunc run(ctx int, cb func()) { cb() }\n");
        assert_eq!(found.functions.len(), 1);
        let run = &found.functions[0];
        assert_eq!(run.name, "run");
        assert_eq!(run.parameters, ["ctx", "cb"]);
        assert_eq!(run.invoked, [1]);
    }

    #[test]
    fn a_forwarded_parameter_names_the_callee_by_its_member() {
        let found = read("package p\n\nfunc wrap(cb func()) { reg.Run(1, cb) }\n");
        assert_eq!(
            found.functions[0].forwards,
            [Forward {
                callee: "Run".to_owned(),
                position: 1,
                parameter: 0,
            }]
        );
    }

    #[test]
    fn only_a_single_returned_name_counts() {
        let found = read(
            "package p\n\nfunc a() func() { return invoke }\n\
             func b() (func(), error) { return invoke, nil }\n\
             func c() func() { return r.run }\n",
        );
        let returned: Vec<&[String]> = found
            .functions
            .iter()
            .map(|function| function.returned.as_slice())
            .collect();
        assert_eq!(
            returned,
            [&["invoke".to_owned()][..], &[], &["run".to_owned()]]
        );
    }

    #[test]
    fn a_closure_returns_for_its_function_and_a_local_type_is_skipped() {
        let found = read(
            "package p\n\nfunc a() { f := func() func() { return inner }; type T struct{}; _ = f }\n",
        );
        assert_eq!(found.functions[0].returned, ["inner"]);
        assert_eq!(found.classes, ["T"]);
    }

    #[test]
    fn a_called_local_bound_from_a_call_names_its_factory() {
        let found = read(
            "package p\n\nfunc a() {\n\tcleanup := setup(t)\n\tdefer cleanup()\n\tx, y := pair()\n\tuse(x, y)\n}\n",
        );
        assert_eq!(found.factories, ["setup"]);
        assert_eq!(found.assigned, ["cleanup", "x"]);
    }

    #[test]
    fn handed_arguments_keep_their_place_and_a_literal_has_no_name() {
        let found = read("package p\n\nfunc a() { run(1, handler, func() {}, obj.method) }\n");
        let handed: Vec<(usize, Option<&str>)> = found
            .handed
            .iter()
            .map(|handed| (handed.position, handed.name.as_deref()))
            .collect();
        assert_eq!(
            handed,
            [(1, Some("handler")), (2, None), (3, Some("method"))]
        );
    }
}
