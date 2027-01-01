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
//! Every name goes through the file's registrations as `register_unique_qn`
//! hands it out (`Taken`): the first takes the plain name, a later one
//! `@line`, then `@line_column`. The functions register before the classes, so
//! a class that shares its name with a `def` has the plain name kept for it
//! (`_reserve_python_class_qns`, issue #2621).

use std::collections::{HashMap, HashSet};
use std::ops::Range;

use tree_sitter::Node;

use super::aliases::{self, ClassBody};
use super::exports::{Exports, Place};
use super::literal::Names;
use super::props::{self, Reader, Subject};
use super::syntax as py;
use super::{overloads, WalkRules, PYTHON_LANGUAGE};
use crate::engine::go::extract::text;
use crate::engine::go::props::{NodeRow, MODULE};
use crate::trees::interface::interface_fingerprint;
use crate::trees::Preorder;

const FUNCTION: &str = "Function";
const METHOD: &str = "Method";
const CLASS: &str = "Class";
/// Between a qualified name's parts (`cs.SEPARATOR_DOT`).
const DOT: &str = ".";
/// Before a variant's line (`cs.DUP_QN_MARKER`) and its column
/// (`cs.DUP_QN_COLUMN_MARKER`).
const DUP_MARKER: &str = "@";
const COLUMN_MARKER: &str = "_";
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

    /// The name `definition` registers under before the registry settles it:
    /// its module's and those of the functions and classes around it
    /// (`scoped_name_parts`), then its own.
    fn natural_name(&self, definition: &Definition<'t>, module_qn: &str) -> String {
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
        parts.push(module_qn.to_owned());
        parts.reverse();
        parts.join(DOT)
    }

    /// `_reserve_python_class_qns`: the plain names kept for a class that
    /// shares its name with a `def` of the file, each with where the first of
    /// that name starts.
    fn reserved(&self, module_qn: &str) -> HashMap<String, (usize, usize)> {
        let functions = self.all.iter().filter(|definition| !definition.is_class);
        let functions: HashSet<&str> = functions.filter_map(Definition::named).collect();
        let mut reserved = HashMap::new();
        for class in self.all.iter().filter(|definition| definition.is_class) {
            if class.named().is_some_and(|name| functions.contains(name)) {
                let start = class.start();
                reserved
                    .entry(self.natural_name(class, module_qn))
                    .and_modify(|first: &mut (usize, usize)| *first = start.min(*first))
                    .or_insert(start);
            }
        }
        reserved
    }
}

/// The names a file's definitions have taken, as the function registry hands
/// them out (`register_unique_qn`).
struct Taken {
    names: HashSet<String>,
    reserved: HashMap<String, (usize, usize)>,
    /// `natural@line` -> the column that first claimed that line.
    variant_columns: HashMap<String, usize>,
}

impl Taken {
    fn register(&mut self, natural: String, start: (usize, usize)) -> String {
        let name = self.unique(natural, start);
        self.names.insert(name.clone());
        name
    }

    fn unique(&mut self, natural: String, start: (usize, usize)) -> String {
        // A definition above the one a name is kept for still takes it.
        let kept = self.reserved.get(&natural).unwrap_or(&start);
        if !self.names.contains(&natural) && *kept >= start {
            return natural;
        }
        let (line, column) = start;
        let variant = format!("{natural}{DUP_MARKER}{line}");
        let claimed = *self
            .variant_columns
            .entry(variant.clone())
            .or_insert(column);
        if claimed == column {
            variant
        } else {
            format!("{variant}{COLUMN_MARKER}{column}")
        }
    }
}

/// What a file is, besides its tree, and what the run reads it by.
pub struct Reading<'r> {
    pub path: &'r str,
    pub module_qn: &'r str,
    pub rules: &'r WalkRules<'r>,
    pub names: &'r dyn Names,
}

/// One file's rows in pass 2's order: its Module's, then each function's,
/// then each class's followed by its methods', under the names its
/// registrations give them.
pub fn extract(root: Node<'_>, source: &[u8], reading: &Reading<'_>) -> Vec<NodeRow> {
    let rules = reading.rules;
    let interface = rules.interface.and_then(|(interface, scopes)| {
        let language = interface.languages.get(PYTHON_LANGUAGE)?;
        Some(interface_fingerprint(
            root, source, language, interface, scopes,
        ))
    });
    let module = props::module(reading.path, root, source, interface);
    let mut rows = vec![NodeRow::new(MODULE, reading.module_qn, module)];
    let reader = Reader {
        source,
        rules: rules.trees,
        exports: Exports::new(root, source, reading.names),
    };
    let definitions = Definitions::of(root, source);
    let folded = overloads::folded(root, source);
    let mut taken = Taken {
        names: HashSet::new(),
        reserved: definitions.reserved(reading.module_qn),
        variant_columns: HashMap::new(),
    };
    // Each class's members, by its place among the definitions.
    let mut members: HashMap<usize, Vec<&Definition<'_>>> = HashMap::new();
    for function in definitions.all.iter().filter(|found| !found.is_class) {
        if folded.contains(&function.node.start_byte()) {
            continue;
        }
        if let Some(class) = definitions.class_of(function) {
            members.entry(class).or_default().push(function);
            continue;
        }
        let natural = definitions.natural_name(function, reading.module_qn);
        let qualified_name = taken.register(natural, function.start());
        let anonymous = function.anonymous();
        let subject = subject_of(function, function.named().unwrap_or(&anonymous));
        let properties = props::callable(subject, &reader);
        rows.push(NodeRow::new(FUNCTION, &qualified_name, properties));
    }
    for (place, class) in definitions.all.iter().enumerate() {
        // Pass 2 registers no class without a name.
        let Some(name) = class.named().filter(|_| class.is_class) else {
            continue;
        };
        let natural = definitions.natural_name(class, reading.module_qn);
        let class_qn = taken.register(natural, class.start());
        let body = class.node.child_by_field_name(py::FIELD_BODY);
        let binds = body.map_or_else(ClassBody::default, |body| aliases::scan(body, source));
        let properties = props::class(subject_of(class, name), &binds, &reader);
        rows.push(NodeRow::new(CLASS, &class_qn, properties));
        let within = body.map_or(0..0, |body| body.byte_range());
        for method in members.remove(&place).unwrap_or_default() {
            let node = method.node;
            // One in the class's header, which only a damaged file has.
            if body.is_none() || node.start_byte() < within.start || node.end_byte() > within.end {
                continue;
            }
            let Some(name) = &method.name else {
                continue;
            };
            let natural = format!("{class_qn}{DOT}{name}");
            let qualified_name = taken.register(natural, method.start());
            let properties = props::method(subject_of(method, name), &binds, &reader);
            rows.push(NodeRow::new(METHOD, &qualified_name, properties));
        }
    }
    rows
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
