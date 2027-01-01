//! What the callable-flow closure of a sync reads of a JavaScript or
//! TypeScript file (`FileFlowFunctions` in
//! `codebase_rag/parsers/callable_flow_scope.py`, issue #3781), as
//! `go::flow_scan` reads a Go file: each function's parameters, those it
//! calls, those it hands on to another call and the names it returns; the
//! types the file declares; and what its calls hand on and the factories
//! whose result it calls.
//!
//! The closure reads every file a sync re-parses, and every file defining a
//! name those files' calls go through. Each answer is the Python scan's for
//! the same bytes, which `test_js_ts_flow_scan.py` compares it with; the
//! closure reads a file here only while the family is on the engine.
//!
//! Of the forms Python's scan knows for every language, these are the
//! family's: a call is a `call_expression`; a member is a
//! `member_expression`, named by its `property`; a return hands back an
//! `identifier` alone; a function written in place is an arrow function or a
//! function expression; and `const f = factory()` is a
//! `variable_declarator`. A cast is looked through, and so is `.bind()` with
//! its like, and an import's alias stands for the name it was given to.

use std::collections::{HashMap, HashSet};

use tree_sitter::Node;

use super::ancestry::Ancestry;
use super::callables::{invoked_parameters, parameter_names};
use super::calls::call_names::BINDERS;
use super::calls::nodes::{field_name, from_the_end, name_of, CASTS};
use super::extract::{kind_in, own_name, registered_name, Captures, CLASSES, FUNCTION_TYPES};
use super::{component, syntax as sx, Grammar, Parsers};
use crate::engine::go::extract::{named_children, text};
use crate::engine::go::flow_scan::{FlowScan, Forward, Function, Handed};
use crate::engine::read::wide_source;
use crate::engine::Engine;

/// A function written in place as an argument (`_FUNCTION_LITERALS`).
const LITERALS: [&str; 2] = [sx::ARROW_FUNCTION, sx::FUNCTION_EXPRESSION];

/// A file to read: its path, by which a component is told, the name of the
/// language it is read as, and its bytes.
pub type Asked = (String, String, Vec<u8>);

impl Engine {
    /// Each file of `sources` parsed and read on the pool; None for a
    /// language outside the family and a parse that did not finish. The
    /// results keep the order of `sources`.
    pub fn js_ts_flow_scans(&self, sources: &[Asked]) -> Vec<Option<FlowScan>> {
        self.map_init_ordered(sources, Parsers::default, |parsers, asked| {
            let (path, language, bytes) = asked;
            let grammar = Grammar::of(language)?;
            // As `grammar_bytes` hands the grammar a wide source, and a
            // component's code without its markup.
            let source = wide_source(bytes).unwrap_or_else(|| bytes.clone());
            let source = component::viewed(source, path);
            let tree = parsers.of(grammar)?.parse(&source, None)?;
            Some(scan(tree.root_node(), &source, grammar))
        })
    }
}

/// What the closure reads of the file under `root`.
fn scan(root: Node<'_>, source: &[u8], grammar: Grammar) -> FlowScan {
    let file = File {
        source,
        aliases: import_aliases(root, source),
        ancestry: Ancestry::of(root),
    };
    let captures = Captures::of(root, grammar);
    let functions = captures.functions.into_iter();
    let classes = captures.classes.into_iter();
    FlowScan {
        functions: functions.map(|node| file.function(node)).collect(),
        classes: classes.filter_map(|node| own_name(node, source)).collect(),
        ..file.calls(root)
    }
}

/// `_import_aliases`: what each name an import renames was called.
fn import_aliases(root: Node<'_>, source: &[u8]) -> HashMap<String, String> {
    from_the_end(root)
        .filter(|node| node.kind() == sx::IMPORT_SPECIFIER)
        .filter_map(|import| {
            let original = field_name(import, sx::FIELD_NAME, source)?;
            let local = field_name(import, sx::FIELD_ALIAS, source)?;
            let simple = original.rsplit('.').next().unwrap_or_default();
            Some((local, simple.to_owned()))
        })
        .collect()
}

/// `_uncast`: what casts are written around.
fn uncast(mut node: Node<'_>) -> Node<'_> {
    while let Some(inner) = Some(node)
        .filter(|node| kind_in(*node, &CASTS))
        .and_then(|node| node.named_child(0))
    {
        node = inner;
    }
    node
}

/// A call's arguments, each at its place among the argument list's named
/// children (`_arguments`).
fn arguments<'t>(call: Node<'t>, source: &[u8]) -> Vec<Node<'t>> {
    let written = call.child_by_field_name(sx::FIELD_ARGUMENTS);
    let written = written.map(named_children).unwrap_or_default().into_iter();
    written.map(|argument| peeled(argument, source)).collect()
}

/// `_peel`: `handler as Fn` and `handler.bind(this)` hand `handler` on.
fn peeled<'t>(node: Node<'t>, source: &[u8]) -> Node<'t> {
    let mut node = uncast(node);
    while let Some(target) = bound(node, source) {
        node = uncast(target);
    }
    node
}

/// What `.bind()` or its like is called on.
fn bound<'t>(call: Node<'t>, source: &[u8]) -> Option<Node<'t>> {
    let method = Some(call)
        .filter(|call| call.kind() == sx::CALL_EXPRESSION)
        .and_then(|call| call.child_by_field_name(sx::FIELD_FUNCTION))
        .filter(|function| function.kind() == sx::MEMBER_EXPRESSION)?;
    let name = method.child_by_field_name(sx::FIELD_PROPERTY)?;
    BINDERS
        .contains(&text(name, source).as_str())
        .then(|| method.child_by_field_name(sx::FIELD_OBJECT))
        .flatten()
}

/// A function's scope as the calls are walked: the one around it, what its
/// variables are bound to a call of, and the names it calls.
#[derive(Default)]
struct Scope {
    around: Option<usize>,
    bound: Vec<(String, String)>,
    called: HashSet<String>,
}

/// `_collect_scope_aliases`: the factories whose result a scope's calls
/// call, bound in it or in one around it.
fn factories(scopes: &[Scope]) -> Vec<String> {
    let mut found: Vec<String> = Vec::new();
    for scope in scopes.iter().filter(|scope| !scope.called.is_empty()) {
        let mut around = Some(scope);
        while let Some(holder) = around {
            let bound = holder.bound.iter();
            let called = bound.filter(|(variable, _)| scope.called.contains(variable));
            found.extend(called.map(|(_, factory)| factory.clone()));
            around = holder.around.map(|index| &scopes[index]);
        }
    }
    unique(found)
}

fn unique(mut names: Vec<String>) -> Vec<String> {
    names.sort_unstable();
    names.dedup();
    names
}

struct File<'t, 's> {
    source: &'s [u8],
    aliases: HashMap<String, String>,
    ancestry: Ancestry<'t>,
}

impl<'t> File<'t, '_> {
    /// `_written_name`: a member by its own name (`api.run` is `run`), any
    /// other node by its text, or by what an import renamed.
    fn written_name(&self, node: Node<'t>) -> Option<String> {
        if node.kind() == sx::MEMBER_EXPRESSION {
            return field_name(node, sx::FIELD_PROPERTY, self.source);
        }
        let written = name_of(node, self.source)?;
        Some(self.aliases.get(&written).cloned().unwrap_or(written))
    }

    /// What a call is written to call.
    fn callee(&self, call: Node<'t>) -> Option<String> {
        self.written_name(call.child_by_field_name(sx::FIELD_FUNCTION)?)
    }

    /// A function as `_flow_functions` reads it.
    fn function(&self, function: Node<'t>) -> Function {
        let name = registered_name(function, self.source, &self.ancestry);
        let parameters = parameter_names(function, self.source);
        let invoked = invoked_parameters(function, self.source).into_iter();
        let mut invoked: Vec<usize> = invoked.map(|(_, place)| place).collect();
        invoked.sort_unstable();
        Function {
            name,
            invoked,
            forwards: self.forwards(function, &parameters),
            parameters,
            returned: self.returned(function),
        }
    }

    /// `_forwards`: the calls handing on one of `parameters` as an argument
    /// by itself.
    fn forwards(&self, function: Node<'t>, parameters: &[String]) -> Vec<Forward> {
        let mut found = Vec::new();
        let body = function.child_by_field_name(sx::FIELD_BODY);
        let Some(body) = body.filter(|_| !parameters.is_empty()) else {
            return found;
        };
        // Of two parameters of one name the last is the one the body sees.
        let place = |name: &str| parameters.iter().rposition(|held| held == name);
        for call in from_the_end(body).filter(|node| node.kind() == sx::CALL_EXPRESSION) {
            let Some(callee) = self.callee(call) else {
                continue;
            };
            let given = arguments(call, self.source).into_iter().enumerate();
            for (position, value) in given.filter(|(_, value)| value.kind() == sx::IDENTIFIER) {
                if let Some(parameter) = place(&text(value, self.source)) {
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

    /// `_returned_names`: the names the function's own returns hand back,
    /// not those of a function or class in it.
    fn returned(&self, function: Node<'t>) -> Vec<String> {
        let mut returned = Vec::new();
        let mut pending = named_children(function);
        while let Some(node) = pending.pop() {
            if kind_in(node, &FUNCTION_TYPES) || kind_in(node, &CLASSES) {
                continue;
            }
            let held = named_children(node);
            if node.kind() == sx::RETURN_STATEMENT {
                let values = held.iter().map(|value| peeled(*value, self.source));
                let named = values.filter(|value| value.kind() == sx::IDENTIFIER);
                returned.extend(named.filter_map(|value| self.written_name(value)));
            }
            pending.extend(held);
        }
        unique(returned)
    }

    /// `_file_calls`: what the file's calls hand on, the factories whose
    /// result they call, and the variables bound to a call.
    fn calls(&self, root: Node<'t>) -> FlowScan {
        let mut handed = Vec::new();
        let mut scopes = vec![Scope::default()];
        let mut pending = vec![(root, 0)];
        while let Some((node, around)) = pending.pop() {
            let mut scope = around;
            if kind_in(node, &FUNCTION_TYPES) {
                scope = scopes.len();
                scopes.push(Scope {
                    around: Some(around),
                    ..Scope::default()
                });
            }
            pending.extend(named_children(node).into_iter().map(|child| (child, scope)));
            match node.kind() {
                sx::VARIABLE_DECLARATOR => scopes[scope].bound.extend(self.binding(node)),
                sx::CALL_EXPRESSION => {
                    scopes[scope].called.extend(self.called_by_name(node));
                    self.hand_on(node, &mut handed);
                }
                _ => {}
            }
        }
        let bound = scopes.iter().flat_map(|scope| &scope.bound);
        FlowScan {
            assigned: unique(bound.map(|(variable, _)| variable.clone()).collect()),
            factories: factories(&scopes),
            handed,
            ..FlowScan::default()
        }
    }

    /// `_binding`: the variable and the factory of `const f = factory()`.
    fn binding(&self, declarator: Node<'t>) -> Option<(String, String)> {
        let variable = declarator
            .child_by_field_name(sx::FIELD_NAME)
            .filter(|name| name.kind() == sx::IDENTIFIER)?;
        let call = Some(uncast(declarator.child_by_field_name(sx::FIELD_VALUE)?))
            .filter(|value| value.kind() == sx::CALL_EXPRESSION)?;
        Some((name_of(variable, self.source)?, self.callee(call)?))
    }

    /// The name a call calls when it is written as a name alone.
    fn called_by_name(&self, call: Node<'t>) -> Option<String> {
        call.child_by_field_name(sx::FIELD_FUNCTION)
            .filter(|callee| callee.kind() == sx::IDENTIFIER)
            .and_then(|callee| name_of(callee, self.source))
    }

    /// `_record_handed_args`: each name, member and function written in
    /// place that a call hands to its callee.
    fn hand_on(&self, call: Node<'t>, handed: &mut Vec<Handed>) {
        let Some(callee) = self.callee(call) else {
            return;
        };
        for (position, value) in arguments(call, self.source).into_iter().enumerate() {
            let name = if kind_in(value, &LITERALS) {
                None
            } else if kind_in(value, &[sx::IDENTIFIER, sx::MEMBER_EXPRESSION]) {
                match self.written_name(value) {
                    Some(name) => Some(name),
                    None => continue,
                }
            } else {
                continue;
            };
            handed.push(Handed {
                callee: callee.clone(),
                position,
                name,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read_as(path: &str, language: &str, source: &str) -> Option<FlowScan> {
        let asked = [(path.into(), language.into(), source.as_bytes().to_vec())];
        Engine::new(1).unwrap().js_ts_flow_scans(&asked).remove(0)
    }

    fn read(source: &str) -> FlowScan {
        read_as("a.ts", "typescript", source).unwrap()
    }

    fn names(scan: &FlowScan) -> Vec<&str> {
        let functions = scan.functions.iter();
        functions.map(|function| function.name.as_str()).collect()
    }

    #[test]
    fn a_function_is_named_by_what_it_is_stored_in_or_by_its_position() {
        let found = read(
            "const kept = function inner() {};\nclass Box { held = () => {}; }\n\
             const table = { keyed: () => {} };\nexports.member = () => {};\n\
             exports['at'] = () => {};\nmodule.exports = () => {};\nrun(() => {});\n",
        );
        assert_eq!(
            names(&found),
            [
                "kept",
                "held",
                "keyed",
                "member",
                "anonymous_4_16",
                "anonymous_5_17",
                "anonymous_6_4"
            ]
        );
        assert_eq!(found.classes, ["Box"]);
    }

    #[test]
    fn a_function_stored_under_a_name_the_parser_missed_goes_by_its_own() {
        let source = "class C {\n   = function given() {};\n}\n";

        let found = read_as("a.js", "javascript", source).unwrap();

        assert_eq!(names(&found), ["given"]);
    }

    #[test]
    fn a_parameter_called_or_handed_on_keeps_its_place() {
        let found = read(
            "import { go as start } from './b';\n\
             function wrap(ctx: any, cb: any) { cb(); start(1, cb.bind(ctx)); reg.run(cb as Fn); }\n",
        );
        let wrap = &found.functions[0];
        assert_eq!(
            (wrap.parameters.len(), wrap.invoked.as_slice()),
            (2, &[1][..])
        );
        let forwards: Vec<_> = wrap
            .forwards
            .iter()
            .map(|forward| (forward.callee.as_str(), forward.position, forward.parameter))
            .collect();
        assert_eq!(forwards, [("run", 0, 1), ("go", 1, 1), ("bind", 0, 0)]);
    }

    #[test]
    fn a_return_is_its_own_functions_and_a_name_alone() {
        let found = read(
            "import { show as shown } from './b';\n\
             function make() { const inner = () => { return hidden; }; if (x) return shown; return api.run; }\n",
        );
        let returned: Vec<_> = found
            .functions
            .iter()
            .map(|function| (function.name.as_str(), function.returned.join(" ")))
            .collect();
        assert_eq!(
            returned,
            [("make", "show".to_owned()), ("inner", "hidden".to_owned())]
        );
    }

    #[test]
    fn a_called_local_names_its_factory_from_its_own_scope_or_one_around() {
        let found = read(
            "function use() { const made = api.make(); return () => { made(1); }; }\n\
             function apart() { const lone = other(); }\nfunction elsewhere() { lone(); }\n",
        );
        assert_eq!(found.factories, ["make"]);
        assert_eq!(found.assigned, ["lone", "made"]);
    }

    #[test]
    fn handed_arguments_keep_their_place_and_a_function_in_place_has_no_name() {
        let found = read("run(1, handler, () => {}, box.method, make());\n");
        let handed: Vec<_> = found
            .handed
            .iter()
            .map(|handed| (handed.position, handed.name.as_deref()))
            .collect();
        assert_eq!(
            handed,
            [(1, Some("handler")), (2, None), (3, Some("method"))]
        );
    }

    #[test]
    fn a_component_is_read_without_its_markup() {
        let source = "<p>{{ gone() }}</p>\n<script>\nconst use = (cb) => { cb(); };\n</script>\n";
        let found = read_as("Part.vue", "tsx", source).unwrap();
        assert_eq!(names(&found), ["use"]);
        assert_eq!(found.functions[0].invoked, [0]);
    }

    #[test]
    fn a_language_outside_the_family_is_not_read() {
        assert!(read_as("a.py", "python", "def a(): pass\n").is_none());
    }
}
