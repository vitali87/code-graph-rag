//! Stage 4 for one Python file (docs/reports/PHASE4_PYTHON.md, section 3):
//! the definitions pass 2 registers from it, read off its tree as the
//! definition processor reads it.
//!
//! Pass 2 finds the functions and classes with a query, which matches one
//! anywhere in the tree, inside a node the parser recovered from an error
//! too. The walk here finds the same: it leaves out only what holds no
//! statement and no error, as the grammar puts no definition there. Pass 2
//! then registers, file by file:
//!
//! - no `typing.overload` stub an implementation follows (`overloads`);
//! - the functions (`_ingest_all_functions`): each but a class's member,
//!   under the names of the functions and classes around it;
//! - the classes (`_process_class_node`), each followed by its methods
//!   (`_ingest_class_methods`): the functions in its body with no other
//!   class or bodied function between.
//!
//! What comes out names no definition yet (`Extracted`): each says what it
//! asks the registry for, below its module's name or its class's, and the
//! registry hands the name out (`fold`). The functions register before the
//! classes, so a class that shares its name with a `def` has the plain name
//! kept for it (`_reserve_python_class_qns`, issue #2621).

use std::collections::{HashMap, HashSet};
use std::ops::Range;

use tree_sitter::Node;

use super::aliases::{self, ClassBody};
use super::bases::{self, Written};
use super::exports::{Exports, Place};
use super::props::{self, Reader, Subject};
use super::syntax as py;
use super::{facts, overloads, Interpreter, WalkRules, PYTHON_LANGUAGE};
use crate::engine::cut_names::CutNames;
use crate::engine::go::extract::text;
use crate::engine::go::facts::TypeFacts;
use crate::engine::go::props::Properties;
use crate::engine::js_ts::facts::{DeclaredConstant, Members};
use crate::engine::merge::Label;
use crate::trees::interface::{callable_parameter_indices, interface_fingerprint};
use crate::trees::Preorder;

/// Between a qualified name's parts (`cs.SEPARATOR_DOT`).
const DOT: &str = ".";
/// What a function or a class with no name is called by, before its row and
/// column (`cs.PREFIX_ANONYMOUS`).
const ANONYMOUS: &str = "anonymous_";
/// The flag only a type checker sets (`cs.PY_TYPE_CHECKING`).
const TYPE_CHECKING: &str = "TYPE_CHECKING";

/// The nodes a statement can stand in: with no error inside, no other node
/// holds a definition.
const HOLDS_STATEMENTS: [&str; 16] = [
    py::MODULE,
    py::BLOCK,
    py::DECORATED_DEFINITION,
    py::FUNCTION_DEFINITION,
    py::CLASS_DEFINITION,
    py::IF_STATEMENT,
    py::ELIF_CLAUSE,
    py::ELSE_CLAUSE,
    py::FOR_STATEMENT,
    py::WHILE_STATEMENT,
    py::TRY_STATEMENT,
    py::EXCEPT_CLAUSE,
    py::FINALLY_CLAUSE,
    py::WITH_STATEMENT,
    py::MATCH_STATEMENT,
    py::CASE_CLAUSE,
];

/// Whether a statement may stand under `node`: the grammar puts none under
/// any other kind of node, but the parser may have under one with an error.
pub fn may_hold_statements(node: Node<'_>) -> bool {
    HOLDS_STATEMENTS.contains(&node.kind()) || node.has_error()
}

/// A function or class of a file, and where it is written.
#[derive(Debug, Clone)]
pub struct Definition<'t> {
    pub node: Node<'t>,
    /// The `decorated_definition` it is in.
    pub decorated: Option<Node<'t>>,
    pub is_class: bool,
    /// Its `name` field's text; None for a node without the field.
    pub name: Option<String>,
    /// The function or class right around it, by its place in
    /// `Definitions::all`.
    pub outer: Option<usize>,
    pub place: Place,
    /// Inside a function that has a body.
    pub in_body: bool,
    /// In the body of an `if TYPE_CHECKING:` (`under_type_checking`).
    pub type_checking: bool,
    has_body: bool,
}

impl Definition<'_> {
    /// Its line from 1 and its column, which its registration goes by.
    fn start(&self) -> (usize, usize) {
        let start = self.node.start_position();
        (start.row + 1, start.column)
    }

    /// The name it has, if any.
    fn named(&self) -> Option<&str> {
        self.name.as_deref().filter(|name| !name.is_empty())
    }

    fn anonymous(&self) -> String {
        let start = self.node.start_position();
        format!("{ANONYMOUS}{}_{}", start.row, start.column)
    }
}

/// The body of an `if` whose condition is the `TYPE_CHECKING` flag itself,
/// bare or qualified (`_is_type_checking_guard`): `not TYPE_CHECKING` guards
/// the code that runs.
fn type_checking_body(statement: Node<'_>, source: &[u8]) -> Option<Range<usize>> {
    let condition = statement.child_by_field_name(py::FIELD_CONDITION)?;
    let flag = if condition.kind() == py::ATTRIBUTE {
        condition.child_by_field_name(py::FIELD_ATTRIBUTE)?
    } else {
        condition
    };
    let guards = flag.kind() == py::IDENTIFIER && text(flag, source) == TYPE_CHECKING;
    let body = statement.child_by_field_name(py::FIELD_CONSEQUENCE)?;
    guards.then(|| body.byte_range())
}

/// Every function and class of a file, in source order.
pub struct Definitions<'t> {
    pub all: Vec<Definition<'t>>,
}

impl<'t> Definitions<'t> {
    pub fn of(root: Node<'t>, source: &[u8]) -> Self {
        let mut all: Vec<Definition<'t>> = Vec::new();
        // The definitions and lambdas around the node the walk is at, by how
        // deep they are; a lambda has no place in `all`.
        let mut around: Vec<(usize, Option<usize>)> = Vec::new();
        let mut decorated: Vec<(usize, Node<'t>)> = Vec::new();
        let mut checked: Vec<(usize, Range<usize>)> = Vec::new();
        let mut walk = Preorder::new(root);
        while let Some(node) = walk.next() {
            let depth = walk.depth();
            while around.last().is_some_and(|(at, _)| *at >= depth) {
                around.pop();
            }
            while decorated.last().is_some_and(|(at, _)| *at >= depth) {
                decorated.pop();
            }
            while checked.last().is_some_and(|(at, _)| *at >= depth) {
                checked.pop();
            }
            let owner = decorated.last().filter(|(at, _)| *at + 1 == depth);
            let kind = node.kind();
            if !may_hold_statements(node) {
                walk.skip_children();
            }
            let is_class = kind == py::CLASS_DEFINITION;
            if is_class || kind == py::FUNCTION_DEFINITION {
                let outer = around.iter().rev().find_map(|(_, place)| *place);
                let around_it = outer.map(|outer| &all[outer]);
                let by_lambda = around.iter().any(|(_, place)| place.is_none());
                all.push(Definition {
                    node,
                    decorated: owner.map(|(_, owner)| *owner),
                    is_class,
                    name: node
                        .child_by_field_name(py::FIELD_NAME)
                        .map(|name| text(name, source)),
                    outer,
                    place: Place {
                        in_function: by_lambda
                            || around_it
                                .is_some_and(|outer| !outer.is_class || outer.place.in_function),
                        in_class: around_it
                            .is_some_and(|outer| outer.is_class || outer.place.in_class),
                    },
                    in_body: around_it
                        .is_some_and(|outer| (!outer.is_class && outer.has_body) || outer.in_body),
                    type_checking: checked
                        .iter()
                        .any(|(_, body)| body.contains(&node.start_byte())),
                    has_body: node.child_by_field_name(py::FIELD_BODY).is_some(),
                });
                around.push((depth, Some(all.len() - 1)));
            } else if kind == py::LAMBDA && node.is_named() {
                around.push((depth, None));
            } else if kind == py::DECORATED_DEFINITION {
                decorated.push((depth, node));
            } else if kind == py::IF_STATEMENT {
                checked.extend(type_checking_body(node, source).map(|body| (depth, body)));
            }
        }
        Definitions { all }
    }

    /// The definitions around `definition`, the nearest first.
    fn around<'d>(
        &'d self,
        definition: &'d Definition<'t>,
    ) -> impl Iterator<Item = (usize, &'d Definition<'t>)> {
        let next = |outer: Option<usize>| outer.map(|outer| (outer, &self.all[outer]));
        std::iter::successors(next(definition.outer), move |(_, here)| next(here.outer))
    }

    /// `is_method_node` and `_method_belongs_directly`: the class
    /// `definition` is a member of, with no other class or bodied function
    /// between.
    pub fn class_of(&self, definition: &Definition<'t>) -> Option<usize> {
        self.around(definition)
            .find(|(_, outer)| outer.is_class || outer.has_body)
            .filter(|(_, outer)| outer.is_class)
            .map(|(place, _)| place)
    }

    /// What contains `definition`, which is no method.
    fn containment(&self, definition: &Definition<'t>) -> Containment {
        self.around(definition)
            .find(|(_, outer)| !outer.is_class)
            .map_or(Containment::Module, |(_, outer)| {
                Containment::Within(self.natural_name(outer))
            })
    }

    /// What `definition` asks to be registered as, below its module's name:
    /// the names of the functions and classes around it
    /// (`scoped_name_parts`), then its own.
    fn natural_name(&self, definition: &Definition<'t>) -> String {
        let own = definition.named();
        let mut parts: Vec<String> =
            vec![own.map_or_else(|| definition.anonymous(), str::to_owned)];
        for (_, outer) in self.around(definition) {
            match outer.named() {
                Some(name) => parts.push(name.to_owned()),
                // Only a function with no name of its own is named by the
                // walk that gives a class with none one
                // (`_build_nested_qualified_name`).
                None if own.is_none() && outer.is_class => parts.push(outer.anonymous()),
                None => {}
            }
        }
        parts.reverse();
        parts.join(DOT)
    }

    /// `_reserve_python_class_qns`: the plain names kept for a class that
    /// shares its name with a `def` of the file, each with where the first of
    /// that name starts.
    fn reserved(&self) -> HashMap<String, (usize, usize)> {
        let functions = self.all.iter().filter(|definition| !definition.is_class);
        let functions: HashSet<&str> = functions.filter_map(Definition::named).collect();
        let mut reserved = HashMap::new();
        for class in self.all.iter().filter(|definition| definition.is_class) {
            if class.named().is_some_and(|name| functions.contains(name)) {
                let start = class.start();
                reserved
                    .entry(self.natural_name(class))
                    .and_modify(|first: &mut (usize, usize)| *first = start.min(*first))
                    .or_insert(start);
            }
        }
        reserved
    }
}

/// What a file is, besides its tree, and what the run reads it by.
pub struct Reading<'r> {
    pub path: &'r str,
    pub rules: &'r WalkRules<'r>,
    pub interpreter: &'r dyn Interpreter,
    /// What its imports bind (`bindings`).
    pub mapping: &'r [(String, String)],
}

/// What contains a definition, as pass 2 finds it while it registers one
/// (`_determine_function_parent`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Containment {
    /// Its module: no function is around it. A class's own class is not
    /// asked after.
    Module,
    /// The function right around it, by the name that one asks for below the
    /// module's.
    Within(String),
    /// Its class, by that one's place among the file's registrations.
    Member(usize),
}

/// A function, class or method as pass 2 asks the registry to register it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Registration {
    pub label: Label,
    pub containment: Containment,
    /// The name it asks for, below its class's for a method, else its
    /// module's.
    pub below: String,
    /// The name it is also found by.
    pub name: String,
    /// Its line from 1 and its column.
    pub start: (usize, usize),
    pub properties: Properties,
    /// A class's bases as it writes them.
    pub bases: Vec<Written>,
    /// What it declares, and its annotations; an enum's members for any class
    /// with a base, as only its name says that it is one.
    pub members: Members,
    /// The parameters its body calls, each with its place among them, `self`
    /// not counted.
    pub invoked: Vec<(String, usize)>,
}

/// A file's rows before its definitions are named.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Extracted {
    /// Its Module's properties.
    pub module: Properties,
    /// The constants the module declares.
    pub constants: Vec<DeclaredConstant>,
    /// Its functions, then its classes, each followed by its methods, in
    /// pass 2's order.
    pub registrations: Vec<Registration>,
    /// The names kept for a class, below the module's, each with where the
    /// class starts.
    pub reserved: HashMap<String, (usize, usize)>,
    /// The `@overload` stubs left out for the definition they describe, by
    /// the byte each starts at, in order.
    pub folded: Vec<usize>,
    /// The names an invalid byte cut short (`cut_names`), which the run
    /// warns of.
    pub cut_names: Vec<String>,
}

/// What pass 2 registers from one file, in its order.
pub fn extract(root: Node<'_>, source: &[u8], reading: &Reading<'_>) -> Extracted {
    let rules = reading.rules;
    let walked_by = rules.interface.and_then(|(interface, scopes)| {
        let language = interface.languages.get(PYTHON_LANGUAGE)?;
        Some((language, interface, scopes))
    });
    let fingerprint = walked_by.map(|(language, interface, scopes)| {
        interface_fingerprint(root, source, language, interface, scopes)
    });
    let invoked = |function: &Definition<'_>| {
        let (language, interface, scopes) = walked_by?;
        callable_parameter_indices(function.node, source, language, interface, scopes)
    };
    let module = props::module(reading.path, root, source, fingerprint);
    let reader = Reader {
        source,
        rules: rules.trees,
        exports: Exports::new(root, source, reading.interpreter),
    };
    let definitions = Definitions::of(root, source);
    let folded = overloads::folded(root, source);
    let cuts = CutNames::of(root, source);
    let mut cut_names = Vec::new();
    let mut check_name = |definition: &Definition<'_>| {
        let (Some(cuts), Some(name)) = (&cuts, definition.named()) else {
            return;
        };
        let token = definition.node.child_by_field_name(py::FIELD_NAME);
        if cuts.cut(name, token) {
            cut_names.push(name.to_owned());
        }
    };
    let groups = rules.groups;
    let constants = groups
        .constants
        .map(|limit| facts::declared_constants(root, source, limit, reading.interpreter));
    let imports: HashMap<&str, &str> = reading
        .mapping
        .iter()
        .filter(|_| groups.variants)
        .map(|(name, target)| (name.as_str(), target.as_str()))
        .collect();
    let annotations =
        |function: &Definition<'_>| facts::type_facts(function.node, source, reading.interpreter);
    let declares = |function: &Definition<'_>, facts: TypeFacts, has_receiver: bool| Members {
        parameters: if groups.parameters {
            facts::declared_parameters(function.node, source, has_receiver)
        } else {
            Vec::new()
        },
        facts: facts.queued(),
        ..Members::default()
    };
    let mut registrations = Vec::new();
    // Each class's methods, by its place among the definitions.
    let mut methods: HashMap<usize, Vec<&Definition<'_>>> = HashMap::new();
    for function in definitions.all.iter().filter(|found| !found.is_class) {
        if folded.contains(&function.node.start_byte()) {
            continue;
        }
        if let Some(class) = definitions.class_of(function) {
            methods.entry(class).or_default().push(function);
            continue;
        }
        let name = function
            .named()
            .map_or_else(|| function.anonymous(), str::to_owned);
        check_name(function);
        let facts = annotations(function);
        registrations.push(Registration {
            label: Label::Function,
            containment: definitions.containment(function),
            below: definitions.natural_name(function),
            start: function.start(),
            properties: props::callable(subject_of(function, &name), &facts, &reader),
            bases: Vec::new(),
            members: declares(function, facts, false),
            invoked: invoked(function).unwrap_or_default(),
            name,
        });
    }
    for (place, class) in definitions.all.iter().enumerate() {
        // Pass 2 registers no class without a name.
        let Some(name) = class.named().filter(|_| class.is_class) else {
            continue;
        };
        let body = class.node.child_by_field_name(py::FIELD_BODY);
        let binds = body.map_or_else(ClassBody::default, |body| aliases::scan(body, source));
        check_name(class);
        let registered = registrations.len();
        let bases = bases::written(class.node, source);
        let members = Members {
            fields: if groups.fields {
                facts::declared_fields(class.node, source)
            } else {
                Vec::new()
            },
            variants: if groups.variants && !bases.is_empty() {
                facts::declared_members(class.node, source, &imports)
            } else {
                Vec::new()
            },
            ..Members::default()
        };
        registrations.push(Registration {
            label: Label::Class,
            containment: definitions.containment(class),
            below: definitions.natural_name(class),
            name: name.to_owned(),
            start: class.start(),
            properties: props::class(subject_of(class, name), &binds, &reader),
            bases,
            members,
            invoked: Vec::new(),
        });
        let within = body.map_or(0..0, |body| body.byte_range());
        for method in methods.remove(&place).unwrap_or_default() {
            let node = method.node;
            // One in the class's header, which only a damaged file has.
            if body.is_none() || node.start_byte() < within.start || node.end_byte() > within.end {
                continue;
            }
            let Some(name) = &method.name else {
                continue;
            };
            // `_skip_method`, where the run leaves local classes' methods out.
            if rules.no_local_methods && method.in_body {
                continue;
            }
            check_name(method);
            let facts = annotations(method);
            let properties = props::method(subject_of(method, name), &facts, &binds, &reader);
            let has_receiver = !facts::is_static(props::decorators(&properties));
            registrations.push(Registration {
                label: Label::Method,
                containment: Containment::Member(registered),
                below: name.clone(),
                name: name.clone(),
                start: method.start(),
                properties,
                bases: Vec::new(),
                members: declares(method, facts, has_receiver),
                invoked: invoked(method).unwrap_or_default(),
            });
        }
    }
    let mut folded: Vec<usize> = folded.into_iter().collect();
    folded.sort_unstable();
    Extracted {
        module,
        folded,
        constants: constants.unwrap_or_default(),
        registrations,
        reserved: definitions.reserved(),
        cut_names,
    }
}

fn subject_of<'d, 't>(definition: &Definition<'t>, name: &'d str) -> Subject<'d, 't> {
    Subject {
        node: definition.node,
        decorated: definition.decorated,
        name,
        place: definition.place,
        type_checking: definition.type_checking,
    }
}
