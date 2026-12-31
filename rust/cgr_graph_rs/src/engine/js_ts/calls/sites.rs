//! The calls a call site's own shape names a function of
//! (`_ingest_js_call_site` in `call_processor.py`), whatever a name lookup
//! says: the name only a function expression's own body knows, the function
//! `run.call(this)` runs, a function expression called where it is written,
//! and one that is an operand of the callee. Each is found by where it is
//! written, so a namesake is never taken for it.

use tree_sitter::Node;

use super::bare::{unwrapped, Collector, Entry};
use super::nodes::{field_text, CASTS, FUNCTION_VALUES};
use super::types::Typer;
use crate::engine::go::extract::{named_children, text};
use crate::engine::js_ts::commonjs::INVOKE_METHODS;
use crate::engine::js_ts::extract::{kind_in, named_expression_binding, same, span, Location};
use crate::engine::js_ts::syntax as sx;

/// The operators that evaluate to one of their operands
/// (`cs.JS_SHORT_CIRCUIT_OPERATORS`).
pub(super) const SHORT_CIRCUIT: [&str; 3] = ["||", "??", "&&"];
const NAMED_EXPRESSIONS: [&str; 2] = [sx::FUNCTION_EXPRESSION, sx::GENERATOR_FUNCTION];

/// A node's named children, comments aside.
fn values(node: Node<'_>) -> impl Iterator<Item = Node<'_>> {
    named_children(node)
        .into_iter()
        .filter(|child| child.kind() != sx::COMMENT)
}

/// `_iife_wrapper_inner`: the value under one wrapper that hands it on.
fn inner_value(node: Node<'_>) -> Option<Node<'_>> {
    match node.kind() {
        sx::PARENTHESIZED_EXPRESSION => values(node).next(),
        sx::SEQUENCE_EXPRESSION => named_children(node).pop(),
        _ if kind_in(node, &CASTS) => node.named_child(0),
        _ => None,
    }
}

/// The two operands one of which a branching expression evaluates to.
fn branches(node: Node<'_>, source: &[u8]) -> Option<[&'static str; 2]> {
    match node.kind() {
        sx::TERNARY_EXPRESSION => Some([sx::FIELD_CONSEQUENCE, sx::FIELD_ALTERNATIVE]),
        sx::BINARY_EXPRESSION => field_text(node, sx::FIELD_OPERATOR, source)
            .filter(|operator| SHORT_CIRCUIT.contains(&operator.as_str()))
            .map(|_| [sx::FIELD_LEFT, sx::FIELD_RIGHT]),
        _ => None,
    }
}

impl<'c, 't> Typer<'c, 't> {
    /// `_recorded_caller`: where a function is registered.
    pub(super) fn landed(self, function: Node<'t>) -> Option<&'c Location> {
        self.view
            .recorded(self.module_qn(), span(function))
            .filter(|landed| self.view.is_registered(&landed.qualified_name))
    }

    /// `_js_expression_alias`: the function whose own name a bare call reads
    /// in its body: `const run = function work() { work(); }`. A parameter or
    /// a local as near shadows it.
    pub(super) fn own_name(
        self,
        bindings: &Collector<'t>,
        call: Node<'t>,
        name: &str,
    ) -> Option<&'c Location> {
        let callee = call
            .child_by_field_name(sx::FIELD_FUNCTION)
            .filter(|callee| callee.kind() == sx::IDENTIFIER)?;
        self.private_function(bindings, callee, name)
    }

    /// `_js_private_function`: the same of any read of the name.
    pub(super) fn private_function(
        self,
        bindings: &Collector<'t>,
        read: Node<'t>,
        name: &str,
    ) -> Option<&'c Location> {
        let entries: Vec<Entry<'t>> = bindings.at(name, read.start_byte()).collect();
        let is_within = |inner: Node<'t>, outer: Node<'t>| {
            outer.start_byte() <= inner.start_byte() && inner.end_byte() <= outer.end_byte()
        };
        let function = entries
            .iter()
            .filter(|entry| entry.names_itself())
            .filter_map(|entry| entry.function)
            .find(|function| {
                let is_stored =
                    named_expression_binding(*function, self.source(), self.file.ancestry())
                        .is_some_and(|name| !name.is_empty());
                is_stored
                    && !entries.iter().any(|other| {
                        !other.function.is_some_and(|other| same(other, *function))
                            && other.scope.is_some_and(|scope| is_within(scope, *function))
                    })
            })?;
        self.landed(function)
    }

    /// `_js_fn_call_receiver_binding`: the function `run.call(..)` and
    /// `run.apply(..)` run, where `run` can be nothing else.
    pub(super) fn applied(self, bindings: &Collector<'t>, call: Node<'t>) -> Option<&'c Location> {
        let callee = call
            .child_by_field_name(sx::FIELD_FUNCTION)
            .filter(|callee| callee.kind() == sx::MEMBER_EXPRESSION)?;
        field_text(callee, sx::FIELD_PROPERTY, self.source())
            .filter(|method| INVOKE_METHODS.contains(&method.as_str()))?;
        let receiver = unwrapped(callee.child_by_field_name(sx::FIELD_OBJECT)?);
        if receiver.kind() != sx::IDENTIFIER {
            return None;
        }
        let name = text(receiver, self.source());
        let mut entries = bindings.at(&name, call.start_byte());
        let only = entries.next()?;
        if entries.next().is_some() {
            return None;
        }
        self.landed(only.function?)
    }

    /// `_js_named_iife_callee`: the function expression called where it is
    /// written. One with no name, bare or in one pair of parentheses, is
    /// registered by its place and found by name.
    pub(super) fn invoked(self, call: Node<'t>) -> Option<&'c Location> {
        let mut callee = call.child_by_field_name(sx::FIELD_FUNCTION)?;
        let (mut parentheses, mut others) = (0, 0);
        while let Some(inner) = inner_value(callee) {
            if callee.kind() == sx::PARENTHESIZED_EXPRESSION {
                parentheses += 1;
            } else {
                others += 1;
            }
            callee = inner;
        }
        let is_plain = others == 0 && parentheses <= 1;
        let is_unnamed =
            || field_text(callee, sx::FIELD_NAME, self.source()).is_none_or(|name| name.is_empty());
        if !kind_in(callee, &NAMED_EXPRESSIONS) || (is_plain && is_unnamed()) {
            return None;
        }
        self.landed(callee)
    }

    /// `_js_branch_callee_functions`: the functions written as operands of a
    /// callee that is one of several: `(c ? function () {} : g)()`.
    pub(super) fn branch_callees(self, call: Node<'t>) -> Vec<&'c Location> {
        let mut found = Vec::new();
        let mut is_branched = false;
        let callee = call.child_by_field_name(sx::FIELD_FUNCTION);
        let mut waiting: Vec<Node<'t>> = callee.into_iter().collect();
        while let Some(node) = waiting.pop() {
            let landed = kind_in(node, &FUNCTION_VALUES)
                .then(|| self.landed(node))
                .flatten();
            if let Some(landed) = landed {
                found.push(landed);
            } else if let Some(operands) = branches(node, self.source()) {
                is_branched = true;
                let operands = operands.into_iter();
                waiting.extend(operands.filter_map(|field| node.child_by_field_name(field)));
            } else if node.kind() == sx::SEQUENCE_EXPRESSION {
                waiting.extend(named_children(node).pop());
            } else if node.kind() == sx::PARENTHESIZED_EXPRESSION || kind_in(node, &CASTS) {
                waiting.extend(values(node));
            }
        }
        if is_branched {
            found
        } else {
            Vec::new()
        }
    }
}
