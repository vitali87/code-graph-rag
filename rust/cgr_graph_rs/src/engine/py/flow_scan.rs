//! What the callable-flow closure of a sync reads of a Python file
//! (`FileFlowFunctions` in `codebase_rag/parsers/callable_flow_scope.py`,
//! issue #3781), as `js_ts::flow_scan` reads a JavaScript one: each function's
//! parameters, those it calls, those it hands on to another call, and the
//! names and calls it returns; the classes the file declares, with what their
//! constructors keep and call; and what its calls hand on, the factories whose
//! result they call, and the members they call.
//!
//! Each answer is the Python scan's for the same bytes, which
//! `test_python_engine_sync_reads.py` compares it with; the closure reads a file here
//! only while Python is on the engine. Of the forms Python's scan knows for
//! every language, these are Python's: a call is a `call`; a member is an
//! `attribute`, named by its own name; a function written in place is a
//! `lambda`; `f = factory()` is an `assignment`; and an import's alias stands
//! for the name it was given to.

use std::collections::{HashMap, HashSet};

use tree_sitter::Node;

use super::constructors::{self, parameters, Constructor};
use super::extract::{Definition, Definitions};
use super::types::returns::SELF;
use super::{syntax as py, Interpreter, PYTHON_LANGUAGE};
use crate::engine::callable_flow::Place;
use crate::engine::go::extract::{children, named_children, text};
use crate::engine::js_ts::calls::nodes::{field_name, from_the_end, name_of};
use crate::engine::Engine;
use crate::trees::interface::{invoked_parameters, InterfaceRules};
use crate::trees::scopes::ScopeRules;

/// Between the parts of a dotted name.
const DOT: char = '.';

/// A call that hands on the function's own parameter at `parameter`
/// (`_Forward`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Forward {
    pub callee: String,
    pub place: Place,
    pub parameter: usize,
}

/// A function, or a class by what its instances call of its constructor's
/// parameters (`_Function`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Function {
    pub name: String,
    pub parameters: Vec<String>,
    /// The positions of the parameters it calls.
    pub invoked: Vec<usize>,
    pub forwards: Vec<Forward>,
    /// The simple names its own returns hand back.
    pub returned: Vec<String>,
    /// Those whose call they return.
    pub called: Vec<String>,
}

/// One argument a call hands on (`_Handed`): a name, or with none a function
/// written in place.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Handed {
    pub callee: String,
    pub place: Place,
    pub name: Option<String>,
}

/// A Python file as the closure reads it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FlowScan {
    pub functions: Vec<Function>,
    /// The names of the classes it declares.
    pub classes: Vec<String>,
    /// What those with an `__init__` or annotated names keep of what they are
    /// made with (`ctor_specs`), of two of one name the last.
    pub constructors: Vec<(String, Constructor)>,
    /// The factories whose result its calls call (`factory()(cb)`,
    /// `f = factory(); f(cb)`).
    pub factories: Vec<String>,
    pub handed: Vec<Handed>,
    /// The variables it assigns.
    pub assigned: Vec<String>,
    /// The members its calls call.
    pub attribute_calls: Vec<String>,
}

impl Engine {
    /// Each file of `sources`, its path from the root and its bytes, parsed
    /// and read on the pool; None for a parse that did not finish. The results
    /// keep the order of `sources`.
    pub fn python_flow_scans(
        &self,
        sources: &[(String, Vec<u8>)],
        (interface, scopes): (&InterfaceRules, &ScopeRules),
        interpreter: &dyn Interpreter,
    ) -> Vec<Option<FlowScan>> {
        self.python_parsed(sources, interpreter, |root, source| {
            let aliases = import_aliases(root, source);
            let file = File {
                source,
                aliases,
                interface,
                scopes,
            };
            file.scan(root)
        })
    }
}

/// `_import_aliases`: what each name an import renames was called.
fn import_aliases(root: Node<'_>, source: &[u8]) -> HashMap<String, String> {
    from_the_end(root)
        .filter(|node| node.kind() == py::ALIASED_IMPORT)
        .filter_map(|import| {
            let original = field_name(import, py::FIELD_NAME, source)?;
            let local = field_name(import, py::FIELD_ALIAS, source)?;
            let simple = original.rsplit(DOT).next().unwrap_or_default();
            Some((local, simple.to_owned()))
        })
        .collect()
}

fn unique(mut names: Vec<String>) -> Vec<String> {
    names.sort_unstable();
    names.dedup();
    names
}

/// A function's scope as the calls are walked: the one around it, what its
/// variables are bound to a call of, and the names it calls.
#[derive(Default)]
struct Scope {
    around: Option<usize>,
    bound: Vec<(String, String)>,
    called: HashSet<String>,
}

/// `_collect_scope_aliases`: the factories whose result a scope's calls call,
/// bound in it or in one around it.
fn aliased(scopes: &[Scope]) -> Vec<String> {
    let mut found = Vec::new();
    for scope in scopes.iter().filter(|scope| !scope.called.is_empty()) {
        let mut around = Some(scope);
        while let Some(holder) = around {
            let bound = holder.bound.iter();
            let called = bound.filter(|(variable, _)| scope.called.contains(variable));
            found.extend(called.map(|(_, factory)| factory.clone()));
            around = holder.around.map(|index| &scopes[index]);
        }
    }
    found
}

struct File<'s> {
    source: &'s [u8],
    aliases: HashMap<String, String>,
    interface: &'s InterfaceRules,
    scopes: &'s ScopeRules,
}

impl File<'_> {
    fn scan(&self, root: Node<'_>) -> FlowScan {
        let definitions = Definitions::of(root, self.source).all;
        let (classes, functions): (Vec<_>, Vec<_>) = definitions
            .iter()
            .partition(|definition| definition.is_class);
        let mut functions: Vec<Function> = functions
            .into_iter()
            .filter_map(|function| self.function(function))
            .collect();
        let mut constructors: Vec<(String, Constructor)> = Vec::new();
        let named =
            |class: &&Definition<'_>| class.name.as_ref().is_some_and(|name| !name.is_empty());
        let classes: Vec<_> = classes.into_iter().filter(named).collect();
        for class in &classes {
            let name = class.name.clone().unwrap_or_default();
            let Some(body) = class.node.child_by_field_name(py::FIELD_BODY) else {
                continue;
            };
            let constructor = Constructor::of(body, self.source);
            let invoked = self.invoked_slots(body, &constructor);
            if !invoked.is_empty() {
                functions.push(Function {
                    name: name.clone(),
                    parameters: constructor.parameters.clone(),
                    invoked,
                    ..Function::default()
                });
            }
            if !constructor.parameters.is_empty()
                || constructors::has_initializer(body, self.source)
            {
                constructors.retain(|(held, _)| *held != name);
                constructors.push((name, constructor));
            }
        }
        let classes = classes.iter().filter_map(|class| class.name.clone());
        FlowScan {
            functions,
            classes: unique(classes.collect()),
            constructors,
            ..self.calls(root)
        }
    }

    /// `_written_name`: a member by its own name (`registry.make` is `make`),
    /// any other node by its text, or by what an import renamed.
    fn written_name(&self, node: Node<'_>) -> Option<String> {
        if node.kind() == py::ATTRIBUTE {
            return field_name(node, py::FIELD_ATTRIBUTE, self.source);
        }
        let written = name_of(node, self.source)?;
        Some(self.aliases.get(&written).cloned().unwrap_or(written))
    }

    /// A call's arguments (`_arguments`): each positional one at its place
    /// among those that are no keywords, each keyword's value under its name.
    fn arguments<'t>(&self, call: Node<'t>) -> Vec<(Place, Node<'t>)> {
        let written = call.child_by_field_name(py::FIELD_ARGUMENTS);
        let mut position = 0;
        let placed = |argument: Node<'t>| {
            if argument.kind() == py::KEYWORD_ARGUMENT {
                let value = argument.child_by_field_name(py::FIELD_VALUE)?;
                let name = field_name(argument, py::FIELD_NAME, self.source)?;
                return Some((Place::Name(name), value));
            }
            position += 1;
            Some((Place::Position(position - 1), argument))
        };
        let written = written.map(named_children).unwrap_or_default().into_iter();
        written.filter_map(placed).collect()
    }

    /// A function as `_flow_functions` reads it; None for one without a name.
    fn function(&self, function: &Definition<'_>) -> Option<Function> {
        let name = function.name.clone().filter(|name| !name.is_empty())?;
        let node = function.node;
        let parameters = parameters(node, self.source);
        let language = self.interface.languages.get(PYTHON_LANGUAGE);
        let invoked = language.and_then(|language| {
            invoked_parameters(node, self.source, language, self.interface, self.scopes)
        });
        let invoked = invoked.unwrap_or_default().into_iter();
        let mut invoked: Vec<usize> = invoked.map(|found| found.position).collect();
        invoked.sort_unstable();
        let (returned, called) = self.returned(node);
        Some(Function {
            name,
            invoked,
            forwards: self.forwards(node, &parameters),
            parameters,
            returned,
            called,
        })
    }

    /// `_forwards`: the calls handing on one of `parameters` as an argument
    /// by itself.
    fn forwards(&self, function: Node<'_>, parameters: &[String]) -> Vec<Forward> {
        let mut found = Vec::new();
        let body = function.child_by_field_name(py::FIELD_BODY);
        let Some(body) = body.filter(|_| !parameters.is_empty()) else {
            return found;
        };
        for call in from_the_end(body).filter(|node| node.kind() == py::CALL) {
            let callee = call.child_by_field_name(py::FIELD_FUNCTION);
            let Some(callee) = callee.and_then(|callee| self.written_name(callee)) else {
                continue;
            };
            let given = self.arguments(call).into_iter();
            for (place, value) in given.filter(|(_, value)| value.kind() == py::IDENTIFIER) {
                let name = text(value, self.source);
                // Of two parameters of one name the last is the one the body
                // sees.
                if let Some(parameter) = parameters.iter().rposition(|held| *held == name) {
                    found.push(Forward {
                        callee: callee.clone(),
                        place,
                        parameter,
                    });
                }
            }
        }
        found
    }

    /// `_returned_names`: the names the function's own returns hand back and
    /// those whose call they return, not those of a function or class in it.
    fn returned(&self, function: Node<'_>) -> (Vec<String>, Vec<String>) {
        let (mut returned, mut called) = (Vec::new(), Vec::new());
        let mut pending = named_children(function);
        while let Some(node) = pending.pop() {
            if constructors::NESTED.contains(&node.kind()) {
                continue;
            }
            let held = named_children(node);
            if node.kind() == py::RETURN_STATEMENT {
                for value in &held {
                    let is_call = value.kind() == py::CALL;
                    let value = match is_call {
                        true => value.child_by_field_name(py::FIELD_FUNCTION),
                        false => Some(*value),
                    };
                    let value = value
                        .filter(|value| matches!(value.kind(), py::IDENTIFIER | py::ATTRIBUTE));
                    let into = if is_call { &mut called } else { &mut returned };
                    into.extend(value.and_then(|value| self.written_name(value)));
                }
            }
            pending.extend(held);
        }
        (unique(returned), unique(called))
    }

    /// `invoked_constructor_slots`: the constructor's parameters that the
    /// class's methods call as the attributes that keep them.
    fn invoked_slots(&self, body: Node<'_>, constructor: &Constructor) -> Vec<usize> {
        if constructor.parameters.is_empty() {
            return Vec::new();
        }
        let mut calls = HashSet::new();
        let mut pending = named_children(body);
        while let Some(node) = pending.pop() {
            if node.kind() == py::CLASS_DEFINITION {
                continue;
            }
            let callee = (node.kind() == py::CALL)
                .then(|| node.child_by_field_name(py::FIELD_FUNCTION))
                .flatten()
                .filter(|callee| callee.kind() == py::ATTRIBUTE)
                .map(|callee| text(callee, self.source));
            let of_instance = callee.as_deref().and_then(|callee| {
                let member = callee.strip_prefix(SELF)?.strip_prefix(DOT)?;
                Some(member.to_owned())
            });
            calls.extend(of_instance);
            pending.extend(named_children(node));
        }
        let parameters = constructor.parameters.iter().enumerate();
        let called = parameters.filter(|(_, name)| calls.contains(constructor.attribute(name)));
        called.map(|(position, _)| position).collect()
    }

    /// `_file_calls`: what the file's calls hand on, the factories whose
    /// result they call, the members they call, and the variables it assigns.
    fn calls(&self, root: Node<'_>) -> FlowScan {
        let mut found = FlowScan::default();
        let mut scopes = vec![Scope::default()];
        let mut pending = vec![(root, 0)];
        while let Some((node, around)) = pending.pop() {
            let mut scope = around;
            if node.kind() == py::FUNCTION_DEFINITION && node != root {
                scope = scopes.len();
                scopes.push(Scope {
                    around: Some(around),
                    ..Scope::default()
                });
            }
            pending.extend(children(node).into_iter().map(|child| (child, scope)));
            match node.kind() {
                py::ASSIGNMENT => self.assign(node, &mut scopes[scope], &mut found),
                py::CALL => self.call(node, &mut scopes[scope], &mut found),
                _ => {}
            }
        }
        found.factories.extend(aliased(&scopes));
        FlowScan {
            factories: unique(found.factories),
            assigned: unique(found.assigned),
            attribute_calls: unique(found.attribute_calls),
            ..found
        }
    }

    /// `_record_binding_node`: the variable an assignment binds, and the
    /// factory whose call it is bound to.
    fn assign(&self, assignment: Node<'_>, scope: &mut Scope, found: &mut FlowScan) {
        let target = assignment.child_by_field_name(py::FIELD_LEFT);
        let target = target.filter(|target| target.kind() == py::IDENTIFIER);
        let Some(variable) = target.and_then(|target| name_of(target, self.source)) else {
            return;
        };
        found.assigned.push(variable.clone());
        let factory = assignment
            .child_by_field_name(py::FIELD_RIGHT)
            .filter(|value| value.kind() == py::CALL)
            .and_then(|call| call.child_by_field_name(py::FIELD_FUNCTION))
            .and_then(|factory| self.written_name(factory));
        scope
            .bound
            .extend(factory.map(|factory| (variable, factory)));
    }

    /// `_record_call_node`: what a call calls, and each name, member and
    /// function written in place that it hands to its callee.
    fn call(&self, call: Node<'_>, scope: &mut Scope, found: &mut FlowScan) {
        let Some(callee) = call.child_by_field_name(py::FIELD_FUNCTION) else {
            return;
        };
        match callee.kind() {
            py::IDENTIFIER => scope.called.extend(name_of(callee, self.source)),
            py::ATTRIBUTE => {
                found
                    .attribute_calls
                    .extend(field_name(callee, py::FIELD_ATTRIBUTE, self.source))
            }
            _ => {}
        }
        let mut inner = Some(callee);
        while let Some(chained) = inner.filter(|inner| inner.kind() == py::CALL) {
            inner = chained.child_by_field_name(py::FIELD_FUNCTION);
        }
        let inner = inner.filter(|inner| *inner != callee);
        found
            .factories
            .extend(inner.and_then(|inner| self.written_name(inner)));
        let Some(callee) = self.written_name(callee) else {
            return;
        };
        for (place, value) in self.arguments(call) {
            let name = match value.kind() {
                py::LAMBDA => None,
                py::IDENTIFIER | py::ATTRIBUTE => match self.written_name(value) {
                    Some(name) => Some(name),
                    None => continue,
                },
                _ => continue,
            };
            found.handed.push(Handed {
                callee: callee.clone(),
                place,
                name,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::Stub;
    use super::*;
    use crate::trees::tests::{interface_rules, scope_rules};

    fn scans(sources: &[(&str, &str)]) -> Vec<Option<FlowScan>> {
        let sources: Vec<_> = sources
            .iter()
            .map(|(path, source)| ((*path).to_owned(), source.as_bytes().to_vec()))
            .collect();
        let rules = (&interface_rules(), &scope_rules());
        Engine::new(2)
            .unwrap()
            .python_flow_scans(&sources, rules, &Stub)
    }

    fn read(source: &str) -> FlowScan {
        scans(&[("a.py", source)]).remove(0).unwrap()
    }

    fn handed(scan: &FlowScan) -> Vec<(&str, Place, Option<&str>)> {
        let handed = scan.handed.iter();
        let mut handed: Vec<_> = handed
            .map(|handed| {
                (
                    handed.callee.as_str(),
                    handed.place.clone(),
                    handed.name.as_deref(),
                )
            })
            .collect();
        handed.sort_unstable_by_key(|(callee, place, name)| {
            (*callee, format!("{place:?}"), name.map(str::to_owned))
        });
        handed
    }

    #[test]
    fn a_parameter_called_or_handed_on_keeps_its_place() {
        let found = read(
            "from b import go as start\n\
             def wrap(ctx, cb, *rest):\n    cb()\n    start(1, cb)\n    reg.run(fn=cb)\n",
        );
        let wrap = &found.functions[0];
        assert_eq!(wrap.name, "wrap");
        assert_eq!(wrap.parameters[..2], ["ctx", "cb"]);
        assert_eq!(wrap.invoked, [1]);
        let forwards: Vec<_> = wrap
            .forwards
            .iter()
            .map(|forward| {
                (
                    forward.callee.as_str(),
                    forward.place.clone(),
                    forward.parameter,
                )
            })
            .collect();
        assert_eq!(
            forwards,
            [
                ("run", Place::Name("fn".into()), 1),
                ("go", Place::Position(1), 1),
            ]
        );
    }

    #[test]
    fn a_function_returns_what_its_own_returns_name() {
        let found = read(
            "def f():\n    def g(): return inner\n    if x:\n        return make()\n    return r.own\n",
        );
        let returns: Vec<_> = found
            .functions
            .iter()
            .map(|function| {
                (
                    function.name.as_str(),
                    function.returned.join(" "),
                    function.called.join(" "),
                )
            })
            .collect();
        assert_eq!(
            returns,
            [
                ("f", "own".to_owned(), "make".to_owned()),
                ("g", "inner".to_owned(), String::new()),
            ]
        );
    }

    #[test]
    fn a_class_stands_for_the_parameters_its_methods_call() {
        let found = read(
            "class Job:\n    def __init__(self, fn, at=None):\n        self._fn = fn\n        \
             self.at = at\n    def run(self): self._fn()\n\
             class Plain: pass\n",
        );
        let job = found.functions.iter().find(|held| held.name == "Job");
        assert_eq!(job.unwrap().parameters, ["fn", "at"]);
        assert_eq!(job.unwrap().invoked, [0]);
        assert_eq!(found.classes, ["Job", "Plain"]);
        let (name, kept) = &found.constructors[0];
        assert_eq!((name.as_str(), found.constructors.len()), ("Job", 1));
        assert_eq!(kept.attribute("fn"), "_fn");
    }

    #[test]
    fn of_two_classes_of_one_name_the_last_says_what_it_keeps() {
        let class = |kept: &str| {
            format!("class Job:\n    def __init__(self, {kept}): self.{kept} = {kept}\n")
        };

        let found = read(&(class("one") + &class("two")));

        assert_eq!(found.constructors.len(), 1);
        assert_eq!(found.constructors[0].1.parameters, ["two"]);
    }

    #[test]
    fn a_call_hands_on_names_members_and_functions_written_in_place() {
        let found = read("run(1, one, r.two, lambda: 3, at=four)\nmake()(five)\n");
        assert_eq!(
            handed(&found),
            [
                ("make()", Place::Position(0), Some("five")),
                ("run", Place::Name("at".into()), Some("four")),
                ("run", Place::Position(1), Some("one")),
                ("run", Place::Position(2), Some("two")),
                ("run", Place::Position(3), None),
            ]
        );
        assert_eq!(found.factories, ["make"]);
    }

    #[test]
    fn a_factorys_result_is_called_from_its_own_scope_and_those_within() {
        let found = read(
            "def outer():\n    made = factory()\n    def inner(): made(1)\n\
             def apart(): lone = other()\ndef elsewhere(): lone()\n",
        );
        assert_eq!(found.factories, ["factory"]);
        assert_eq!(found.assigned, ["lone", "made"]);
    }

    #[test]
    fn the_members_its_calls_call_are_named() {
        assert_eq!(
            read("spec.go()\nself.a.b()\nc()\n").attribute_calls,
            ["b", "go"]
        );
    }

    #[test]
    fn the_files_keep_their_order_and_their_own_encoding() {
        let found = scans(&[
            ("a.py", "def one(): pass\n"),
            ("asked.py", "# coding: no-such\n"),
            ("empty.py", ""),
        ]);
        let named: Vec<_> = found
            .iter()
            .map(|scan| {
                let functions = scan.as_ref().unwrap().functions.iter();
                functions.map(|held| held.name.as_str()).collect::<Vec<_>>()
            })
            .collect();
        assert_eq!(named, [vec!["one"], vec!["told"], vec![]]);
    }

    #[test]
    fn a_files_interface_changes_with_its_signatures_and_not_with_its_bodies() {
        let shown = |source: &str, interface: &InterfaceRules| {
            let sources = [("a.py".to_owned(), source.as_bytes().to_vec())];
            let engine = Engine::new(1).unwrap();
            engine
                .python_interfaces(&sources, (interface, &scope_rules()), &Stub)
                .remove(0)
        };
        let rules = interface_rules();
        let before = shown("def one(a): print(a)\n", &rules);

        assert!(before.is_some());
        assert_eq!(shown("def one(a): print(a, 2)\n", &rules), before);
        assert_ne!(shown("def one(a, b): print(a)\n", &rules), before);
        let none = InterfaceRules {
            languages: HashMap::new(),
            ..interface_rules()
        };
        assert_eq!(shown("def one(a): print(a)\n", &none), None);
    }
}
