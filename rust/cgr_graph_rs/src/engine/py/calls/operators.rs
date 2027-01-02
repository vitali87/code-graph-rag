//! The methods that a caller's expressions run without calling them
//! (`_ingest_operator_dispatch_calls` in
//! `codebase_rag/parsers/call_processor.py`): an operator, a subscript, a loop,
//! `len()` and a test of a value run the method of their operand's class that
//! Python names for them, and a call of an instance runs its `__call__`.

use super::body::Body;
use super::classes::Hit;
use super::edges::{Edge, Writing};
use crate::engine::go::calls::walk::CALLS;
use crate::engine::merge::Label;
use crate::engine::py::syntax as py;
use crate::engine::py::types::scopes::NESTED_SCOPES;
use crate::engine::py::types::syntax_node::Syn;

const LEN: &str = "__len__";
const CALL: &str = "__call__";
/// What tests whether a value is true, and what does where it has none.
const TRUTH: [&str; 2] = ["__bool__", LEN];
const MARK: &str = "__";
const SELF: &str = "self";
/// What no operand that is only a name or an attribute of one holds
/// (`cs.PY_OPERAND_REJECT_CHARS`).
const REJECTED: [char; 9] = ['(', ')', '[', ']', '{', '}', '\n', '\t', ' '];
/// The method of each operator between two operands
/// (`cs.PY_BINARY_OPERATOR_DUNDERS`).
const BINARY: [(&str, &str); 13] = [
    ("+", "__add__"),
    ("-", "__sub__"),
    ("*", "__mul__"),
    ("/", "__truediv__"),
    ("//", "__floordiv__"),
    ("%", "__mod__"),
    ("@", "__matmul__"),
    ("**", "__pow__"),
    ("|", "__or__"),
    ("&", "__and__"),
    ("^", "__xor__"),
    ("<<", "__lshift__"),
    (">>", "__rshift__"),
];
/// The method of each operator before one operand
/// (`cs.PY_UNARY_OPERATOR_DUNDERS`).
const UNARY: [(&str, &str); 3] = [("-", "__neg__"), ("+", "__pos__"), ("~", "__invert__")];
/// The methods of a comparison's left and of its right operand
/// (`cs.PY_COMPARISON_DUNDERS`).
const COMPARISON: [(&str, &str, &str); 6] = [
    ("<", "__lt__", "__gt__"),
    ("<=", "__le__", "__ge__"),
    (">", "__gt__", "__lt__"),
    (">=", "__ge__", "__le__"),
    ("==", "__eq__", "__eq__"),
    ("!=", "__ne__", "__ne__"),
];

/// A method that an operand runs; one that `is_reflected` only where the
/// first operand is of another type.
struct Run<'f> {
    operand: Option<Syn<'f>>,
    method: String,
    is_reflected: bool,
}

impl<'f> Run<'f> {
    fn new(operand: Option<Syn<'f>>, method: &str) -> Self {
        Run {
            operand,
            method: method.to_owned(),
            is_reflected: false,
        }
    }

    fn reflected(operand: Option<Syn<'f>>, method: &str) -> Self {
        Run {
            is_reflected: true,
            ..Run::new(operand, method)
        }
    }
}

/// `_DunderDispatch`: what one operator runs, its first operand's methods
/// first.
type Runs<'f> = Vec<Run<'f>>;

fn method_of(operators: &[(&str, &'static str)], operator: &str) -> Option<&'static str> {
    let found = operators.iter().find(|(spelled, _)| *spelled == operator);
    found.map(|(_, method)| *method)
}

fn operator_of(node: Syn<'_>) -> String {
    let operator = node.field(py::FIELD_OPERATOR);
    operator.map_or_else(String::new, |operator| operator.text().into_owned())
}

/// The name that `method` has with `mark` before it: `__radd__`, `__iadd__`.
fn marked(method: &str, mark: char) -> String {
    method.replacen(MARK, &format!("{MARK}{mark}"), 1)
}

/// `_iteration_protocol`: what makes an iterator, and what takes each item.
fn iteration(statement: Syn<'_>) -> [&'static str; 2] {
    if statement.children().iter().any(|child| child.is(py::ASYNC)) {
        ["__aiter__", "__anext__"]
    } else {
        ["__iter__", "__next__"]
    }
}

/// `_comparison_dispatches`: each pair of a chain.
fn compared(node: Syn<'_>) -> Vec<Runs<'_>> {
    let operators = node.fields(py::FIELD_OPERATORS);
    let mut operands = node.named();
    operands.retain(|child| !operators.contains(child) && !child.is(py::COMMENT));
    if operands.len() != operators.len() + 1 {
        return Vec::new();
    }
    let pairs = operands.windows(2).zip(&operators);
    let runs = pairs.filter_map(|(pair, operator)| {
        let (left, right) = (Some(pair[0]), Some(pair[1]));
        let operator = operator.text();
        if operator.split_whitespace().any(|word| word == "in") {
            return Some(vec![Run::new(right, "__contains__")]);
        }
        let found = COMPARISON
            .iter()
            .find(|(spelled, _, _)| *spelled == operator);
        let (_, method, other) = found?;
        let is_reflected = method == other;
        let of_right = Run {
            is_reflected,
            ..Run::new(right, other)
        };
        Some(vec![Run::new(left, method), of_right])
    });
    runs.collect()
}

/// `_call_dispatches`: `len()` of one argument.
fn measured(call: Syn<'_>) -> Option<Runs<'_>> {
    let function = call.field(py::FIELD_FUNCTION)?;
    let arguments = call.field(py::FIELD_ARGUMENTS)?;
    match arguments.named().as_slice() {
        [argument] if function.spells("len") => Some(vec![Run::new(Some(*argument), LEN)]),
        _ => None,
    }
}

/// `_operator_dunder_dispatches`: what `node` runs, which `is_written` where
/// it is the target of an assignment.
fn runs_of(node: Syn<'_>, is_written: bool) -> Vec<Runs<'_>> {
    let left = || node.field(py::FIELD_LEFT);
    let right = || node.field(py::FIELD_RIGHT);
    let found = match node.kind() {
        py::SUBSCRIPT => {
            let method = if is_written {
                "__setitem__"
            } else {
                "__getitem__"
            };
            Some(vec![Run::new(node.field(py::FIELD_VALUE), method)])
        }
        py::COMPARISON_OPERATOR => return compared(node),
        py::CALL => measured(node),
        py::BINARY_OPERATOR => method_of(&BINARY, &operator_of(node)).map(|method| {
            let other = marked(method, 'r');
            vec![Run::new(left(), method), Run::reflected(right(), &other)]
        }),
        py::AUGMENTED_ASSIGNMENT => {
            let operator = operator_of(node);
            let operator = operator.strip_suffix('=').unwrap_or(&operator);
            method_of(&BINARY, operator).map(|method| {
                vec![
                    Run::new(left(), &marked(method, 'i')),
                    Run::new(left(), method),
                    Run::reflected(right(), &marked(method, 'r')),
                ]
            })
        }
        py::UNARY_OPERATOR => method_of(&UNARY, &operator_of(node))
            .map(|method| vec![Run::new(node.field(py::FIELD_ARGUMENT), method)]),
        py::FOR_STATEMENT | py::FOR_IN_CLAUSE => Some(vec![Run::new(right(), iteration(node)[0])]),
        _ => None,
    };
    found.into_iter().collect()
}

/// `_truthiness_operands`: what `node` tests for being true.
fn tested(node: Syn<'_>) -> Vec<Syn<'_>> {
    let fields: &[&str] = match node.kind() {
        py::BOOLEAN_OPERATOR => &[py::FIELD_LEFT, py::FIELD_RIGHT],
        py::NOT_OPERATOR => &[py::FIELD_ARGUMENT],
        py::IF_STATEMENT | py::WHILE_STATEMENT | py::ELIF_CLAUSE | py::CONDITIONAL_EXPRESSION => {
            &[py::FIELD_CONDITION]
        }
        _ => &[],
    };
    fields
        .iter()
        .filter_map(|field| node.field(field))
        .collect()
}

/// `_returns_only_self`: whether the method returns `self`, and nothing else.
fn returns_itself(method: Syn<'_>) -> bool {
    let mut returns = false;
    let mut pending = method.children();
    while let Some(node) = pending.pop() {
        if node.one_of(&NESTED_SCOPES) {
            continue;
        }
        if !node.is(py::RETURN_STATEMENT) {
            pending.extend(node.children());
            continue;
        }
        match node.named().as_slice() {
            [value] if value.is(py::IDENTIFIER) && value.spells(SELF) => returns = true,
            _ => return false,
        }
    }
    returns
}

/// The text of `operand`, where it is a name or an attribute of one.
fn plain(operand: Syn<'_>) -> Option<String> {
    let text = operand.text();
    (!text.is_empty() && !text.contains(REJECTED)).then(|| text.into_owned())
}

impl<'f> Body<'f, '_> {
    /// The types `operand` may have where it is read (`_operand_types`).
    fn operand_types(&self, operand: Option<Syn<'f>>) -> Vec<String> {
        let Some(operand) = operand else {
            return Vec::new();
        };
        if let Some(found) = self.read_types(operand, self.types) {
            return found;
        }
        let held = self.types.get(&*operand.text());
        held.filter(|held| !held.is_empty())
            .cloned()
            .into_iter()
            .collect()
    }

    /// `operator_dunder_receivers`: the classes that a value of the type
    /// `held` may be of, each with its `method`.
    fn running(&self, held: &str, method: &str) -> Vec<(String, Hit<'f>)> {
        let resolver = self.resolver;
        let Some(class) = resolver.instance_of_type(held, self.module_qn) else {
            return Vec::new();
        };
        let classes = resolver.conformers().standing_for(&class).into_iter();
        let found = classes.filter_map(|class| {
            let hit = resolver.classes().member(&class, method)?;
            Some((class, hit))
        });
        let mut found: Vec<(String, Hit<'f>)> = found.collect();
        found.sort_by(|(one, _), (other, _)| one.cmp(other));
        found
    }

    /// `_emit_operator_dunder`: the edges to the `method` of a value of the
    /// type `held`, which stand at `operand`; whether there is any.
    fn run(&self, edges: &mut Vec<Edge>, operand: Syn<'f>, held: &str, method: &str) -> bool {
        let mut targets: Vec<Hit<'f>> = Vec::new();
        for (_, hit) in self.running(held, method) {
            if !targets.contains(&hit) {
                targets.push(hit);
            }
        }
        if targets.is_empty() {
            return false;
        }
        let mut writing = Writing::new(self, operand);
        for hit in targets {
            for variant in writing.variants(&hit.qualified_name) {
                writing.write(CALLS, (hit.label.to_owned(), variant));
            }
        }
        edges.extend(writing.edges());
        true
    }

    /// `_emit_dunder_dispatch`.
    fn operate(&self, edges: &mut Vec<Edge>, runs: &Runs<'f>) {
        let first = runs.first().map(|run| self.operand_types(run.operand));
        for run in runs {
            let types = self.operand_types(run.operand);
            let is_one_type = types.len() == 1 && first.as_ref() == Some(&types);
            let Some(operand) = run.operand.filter(|_| !(run.is_reflected && is_one_type)) else {
                continue;
            };
            if plain(operand).is_some() {
                for held in types {
                    self.run(edges, operand, &held, &run.method);
                }
            }
        }
    }

    /// `_emit_iterator_advance`: what takes each item of what a loop runs over.
    fn iterate(&self, edges: &mut Vec<Edge>, statement: Syn<'f>) {
        let iterable = statement.field(py::FIELD_RIGHT);
        let Some(iterable) = iterable.filter(|iterable| plain(*iterable).is_some()) else {
            return;
        };
        let [creator, advancer] = iteration(statement);
        for held in self.operand_types(Some(iterable)) {
            for (receiver, hit) in self.running(&held, creator) {
                if let Some(iterator) = self.iterator_type(&hit.qualified_name, receiver) {
                    self.run(edges, iterable, &iterator, advancer);
                }
            }
        }
    }

    /// `_python_iterator_type`: the type of what the method that makes an
    /// iterator of a `receiver` returns.
    fn iterator_type(&self, method_qn: &str, receiver: String) -> Option<String> {
        let infer = self.resolver.infer;
        if returns_itself(infer.method_node(method_qn)?) {
            return Some(receiver);
        }
        let returned = infer.method_return(method_qn).ok().flatten();
        returned.filter(|returned| !returned.is_empty())
    }

    /// `_emit_truthiness`: a class without the one method is asked the other.
    fn test(&self, edges: &mut Vec<Edge>, operand: Syn<'f>) {
        if !operand.one_of(&[py::IDENTIFIER, py::ATTRIBUTE]) {
            return;
        }
        let Some(held) = plain(operand).and_then(|text| self.types.get(&text)) else {
            return;
        };
        let _ = TRUTH
            .iter()
            .any(|method| self.run(edges, operand, held, method));
    }

    /// `_emit_instance_call`: a call of an instance, which a variable holds or
    /// a call has made.
    fn call_instance(&self, edges: &mut Vec<Edge>, call: Syn<'f>) {
        let Some(callee) = call.field(py::FIELD_FUNCTION) else {
            return;
        };
        let mut targets: Vec<Hit<'f>> = match callee.kind() {
            py::CALL => self.result_called(callee).into_iter().collect(),
            py::IDENTIFIER | py::ATTRIBUTE => {
                let held = self.types.get(&*callee.text());
                let held = held.filter(|held| !held.is_empty());
                let found = held.map(|held| self.running(held, CALL));
                found.into_iter().flatten().map(|(_, hit)| hit).collect()
            }
            _ => return,
        };
        targets.sort_by(|one, other| {
            let key = (one.label, &one.qualified_name);
            key.cmp(&(other.label, &other.qualified_name))
        });
        targets.dedup();
        for hit in targets {
            let mut writing = Writing::new(self, call);
            writing.called(&hit, CALL);
            edges.extend(writing.edges());
        }
    }

    /// `instance_call_targets`, where the result of the call `callee` is
    /// called: its class's `__call__`.
    fn result_called(&self, callee: Syn<'f>) -> Option<Hit<'f>> {
        let infer = self.resolver.infer;
        let returned = infer.receiver_type(&callee.text(), self.module_qn, self.types);
        let returned = returned.ok().flatten().filter(|found| !found.is_empty())?;
        let class = self.resolver.instance_of_type(&returned, self.module_qn)?;
        let classes = self.resolver.classes();
        let is_class = classes.label(&class) == Some(Label::Class.name());
        classes.member(&class, CALL).filter(|_| is_class)
    }

    /// The edges of every method that the caller's own expressions run so.
    pub fn operators(&self) -> Vec<Edge> {
        let mut edges = Vec::new();
        let children = self.node.children().into_iter();
        let mut pending: Vec<(Syn<'f>, bool)> = children.map(|child| (child, false)).collect();
        while let Some((node, is_written)) = pending.pop() {
            if node.one_of(&[py::FUNCTION_DEFINITION, py::CLASS_DEFINITION]) {
                continue;
            }
            let runs = runs_of(node, is_written);
            for run in &runs {
                self.operate(&mut edges, run);
            }
            if node.one_of(&[py::FOR_STATEMENT, py::FOR_IN_CLAUSE]) {
                self.iterate(&mut edges, node);
            }
            if runs.is_empty() && node.is(py::CALL) {
                self.call_instance(&mut edges, node);
            }
            for operand in tested(node) {
                self.test(&mut edges, operand);
            }
            let target = node.is(py::ASSIGNMENT).then(|| node.field(py::FIELD_LEFT));
            let target = target.flatten();
            let children = node.children().into_iter();
            pending.extend(children.map(|child| (child, target == Some(child))));
        }
        edges
    }
}
