//! The other names a class body gives its methods, and the names it binds to
//! a value that is no method (`codebase_rag/parsers/py/class_aliases.py`,
//! issue #2620): `run = _plain` makes the method a member under a second
//! name, and `run = None` hides a base class's `run`.
//!
//! The scan follows the class's names in source order, the way Python fills
//! them: a right-hand name is the method only if the body has defined it
//! already, and a later `def` or assignment of an alias replaces it. A
//! statement under `if`, `try`, `with`, `for` or `match` may not run, so it
//! adds to what a name may hold instead.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use tree_sitter::Node;

use super::syntax as py;
use crate::engine::go::extract::{named_children, text};

/// How a clause's kind ends, whose blocks run under its statement.
const CLAUSE: &str = "_clause";
/// The targets an assignment unpacks through (`_TARGET_PATTERNS`).
const TARGET_PATTERNS: [&str; 3] = [py::PATTERN_LIST, py::TUPLE_PATTERN, py::LIST_PATTERN];

/// What a class body binds besides its methods' own names.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct ClassBody {
    /// A method's node id -> its other names in the class, sorted.
    pub aliases: HashMap<usize, Vec<String>>,
    /// The names that surely hold no method once the body has run, sorted.
    pub non_method: Vec<String>,
}

/// `scan_class_body_aliases` for the class whose body is `body`.
pub fn scan(body: Node<'_>, source: &[u8]) -> ClassBody {
    Scan::of(body, source).found()
}

/// The names that `body` gives its methods again, each where it stands with
/// the method it may be (`ClassBodyAliases.references`).
pub fn references<'t>(body: Node<'t>, source: &[u8]) -> Vec<(Node<'t>, Node<'t>)> {
    Scan::of(body, source).references
}

/// A statement the scan has yet to read.
enum Pending<'t> {
    /// A block's statement, and whether it may not run.
    Statement(Node<'t>, bool),
    /// A statement or a clause whose blocks are what counts.
    Compound(Node<'t>),
}

struct Scan<'t, 's> {
    source: &'s [u8],
    /// What each name may hold: the methods it names, or nothing.
    bound: BTreeMap<String, Vec<Node<'t>>>,
    aliases: BTreeSet<String>,
    values: BTreeSet<String>,
    /// Each name that is read for a method, with the method.
    references: Vec<(Node<'t>, Node<'t>)>,
}

/// How a statement binds a name.
#[derive(Clone, Copy)]
struct Binding {
    /// It may not run.
    conditional: bool,
    /// It names a method bound before it.
    alias: bool,
    /// With no method, it binds a value; a nested class binds none, being a
    /// node of its own that lookup finds first.
    value: bool,
}

impl<'t, 's> Scan<'t, 's> {
    fn of(body: Node<'t>, source: &'s [u8]) -> Self {
        let mut scan = Scan {
            source,
            bound: BTreeMap::new(),
            aliases: BTreeSet::new(),
            values: BTreeSet::new(),
            references: Vec::new(),
        };
        scan.run(body);
        scan
    }

    /// The body's statements in source order, on a stack of their own, so no
    /// nesting can overflow a worker's.
    fn run(&mut self, body: Node<'t>) {
        let mut pending = Vec::new();
        push_block(body, false, &mut pending);
        while let Some(next) = pending.pop() {
            match next {
                Pending::Statement(node, conditional) => {
                    self.statement(node, conditional, &mut pending);
                }
                Pending::Compound(node) => push_clauses(node, &mut pending),
            }
        }
    }

    fn statement(&mut self, node: Node<'t>, conditional: bool, pending: &mut Vec<Pending<'t>>) {
        let binding = Binding {
            conditional,
            alias: false,
            value: true,
        };
        match node.kind() {
            py::FUNCTION_DEFINITION => self.define(node, vec![node], binding),
            py::DECORATED_DEFINITION => {
                if let Some(inner) = node.child_by_field_name(py::FIELD_DEFINITION) {
                    let is_method = inner.kind() == py::FUNCTION_DEFINITION;
                    let methods = if is_method { vec![inner] } else { Vec::new() };
                    self.define(inner, methods, binding);
                }
            }
            py::CLASS_DEFINITION => {
                let binding = Binding {
                    value: false,
                    ..binding
                };
                self.define(node, Vec::new(), binding);
            }
            py::EXPRESSION_STATEMENT => {
                for child in named_children(node) {
                    if child.kind() == py::ASSIGNMENT {
                        self.assign(child, binding);
                    }
                }
            }
            _ => push_clauses(node, pending),
        }
    }

    fn define(&mut self, definition: Node<'t>, methods: Vec<Node<'t>>, binding: Binding) {
        if let Some(name) = named(definition.child_by_field_name(py::FIELD_NAME), self.source) {
            self.bind(name, &methods, binding);
        }
    }

    fn assign(&mut self, assignment: Node<'t>, binding: Binding) {
        // `a = b = _impl` nests the second assignment as the first's value.
        let mut names = Vec::new();
        let mut unpacked = Vec::new();
        let mut value = Some(assignment);
        while let Some(node) = value.filter(|node| node.kind() == py::ASSIGNMENT) {
            if let Some(left) = node.child_by_field_name(py::FIELD_LEFT) {
                if left.kind() == py::IDENTIFIER {
                    names.extend(named(Some(left), self.source));
                } else if TARGET_PATTERNS.contains(&left.kind()) {
                    let targets = named_children(left);
                    let targets = targets
                        .iter()
                        .filter(|child| child.kind() == py::IDENTIFIER);
                    unpacked.extend(targets.filter_map(|child| named(Some(*child), self.source)));
                }
            }
            value = node.child_by_field_name(py::FIELD_RIGHT);
        }
        // An annotation alone (`x: int`) binds nothing.
        let Some(value) = value else {
            return;
        };
        let methods = self.methods_named_by(value);
        let alias = !methods.is_empty();
        for name in names {
            self.bind(name, &methods, Binding { alias, ..binding });
        }
        for name in unpacked {
            self.bind(name, &[], binding);
        }
    }

    fn methods_named_by(&mut self, value: Node<'t>) -> Vec<Node<'t>> {
        let mut methods = Vec::new();
        for operand in result_operands(value) {
            let held = self.bound.get(&text(operand, self.source));
            let held = held.map_or(&[][..], Vec::as_slice);
            let named = held.iter().map(|method| (operand, *method));
            self.references.extend(named);
            add_new(&mut methods, held);
        }
        methods
    }

    fn bind(&mut self, name: String, methods: &[Node<'t>], binding: Binding) {
        if binding.conditional {
            if !methods.is_empty() {
                self.values.remove(&name);
            }
            if binding.alias {
                self.aliases.insert(name.clone());
            }
            add_new(self.bound.entry(name).or_default(), methods);
            return;
        }
        if binding.alias {
            self.aliases.insert(name.clone());
        } else {
            self.aliases.remove(&name);
        }
        if binding.value && methods.is_empty() {
            self.values.insert(name.clone());
        } else {
            self.values.remove(&name);
        }
        self.bound.insert(name, methods.to_vec());
    }

    /// A name whose only candidate is its own `def` is a method and no alias;
    /// beside another method its `def` stays one.
    fn found(self) -> ClassBody {
        let mut aliases: HashMap<usize, Vec<String>> = HashMap::new();
        for alias in self.aliases {
            let methods = self.bound.get(&alias).map_or(&[][..], Vec::as_slice);
            let own = |method: &Node<'t>| {
                let name = method.child_by_field_name(py::FIELD_NAME);
                named(name, self.source).as_ref() == Some(&alias)
            };
            if methods.iter().all(own) {
                continue;
            }
            for method in methods {
                aliases.entry(method.id()).or_default().push(alias.clone());
            }
        }
        ClassBody {
            aliases,
            non_method: self.values.into_iter().collect(),
        }
    }
}

/// The text of a node that spells a name, None for one of no length.
fn named(node: Option<Node<'_>>, source: &[u8]) -> Option<String> {
    node.map(|node| text(node, source))
        .filter(|name| !name.is_empty())
}

/// `block`'s statements, the first on top.
fn push_block<'t>(block: Node<'t>, conditional: bool, pending: &mut Vec<Pending<'t>>) {
    let statements = named_children(block).into_iter().rev();
    pending.extend(statements.map(|node| Pending::Statement(node, conditional)));
}

/// The blocks of a compound statement or a clause, and its clauses, in
/// source order, the first on top (`_compound`).
fn push_clauses<'t>(node: Node<'t>, pending: &mut Vec<Pending<'t>>) {
    for child in named_children(node).into_iter().rev() {
        if child.kind() == py::BLOCK {
            push_block(child, true, pending);
        } else if child.kind().ends_with(CLAUSE) {
            pending.push(Pending::Compound(child));
        }
    }
}

/// Adds to `held` each of `methods` it does not hold.
fn add_new<'t>(held: &mut Vec<Node<'t>>, methods: &[Node<'t>]) {
    for method in methods {
        if !held.iter().any(|known| known.id() == method.id()) {
            held.push(*method);
        }
    }
}

/// `_result_operands`: the names an expression can evaluate to, in source
/// order: either branch of a conditional and either operand of `or` and
/// `and`, through any parentheses.
fn result_operands(value: Node<'_>) -> Vec<Node<'_>> {
    let mut operands = Vec::new();
    let mut pending = vec![value];
    while let Some(node) = pending.pop() {
        match node.kind() {
            py::IDENTIFIER => operands.push(node),
            py::PARENTHESIZED_EXPRESSION => pending.extend(named_children(node)),
            py::BOOLEAN_OPERATOR => {
                let sides = [py::FIELD_LEFT, py::FIELD_RIGHT];
                pending.extend(
                    sides
                        .into_iter()
                        .filter_map(|side| node.child_by_field_name(side)),
                );
            }
            py::CONDITIONAL_EXPRESSION => {
                // The grammar gives the operands no fields: they are the
                // value, the condition and the other value.
                match named_children(node).as_slice() {
                    [value, _, other] => pending.extend([*value, *other]),
                    branches => pending.extend(branches),
                }
            }
            _ => {}
        }
    }
    operands.sort_by_key(|operand| operand.start_byte());
    operands
}

#[cfg(test)]
mod tests;
